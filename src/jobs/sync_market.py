"""Ingesta idempotente de precios históricos, FX y metadatos de ETFs en market.db."""

from __future__ import annotations

import argparse
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import pandas as pd
import yaml
from dotenv import load_dotenv

from src.db.schema import connect_sqlite, init_market_db

DEFAULT_POLICY_PATH = Path("config/politica.yaml")
DEFAULT_FX_PAIRS = [("EUR", "USD"), ("PEN", "USD")]
DEFAULT_YF_CACHE_DIR = "/tmp/yfinance_cache"
DEFAULT_REQUEST_DELAY = 0.75
DEFAULT_MAX_RETRIES = 3


def _load_policy(policy_path: str | Path | None = None) -> dict[str, Any]:
    path = Path(policy_path or DEFAULT_POLICY_PATH)
    if not path.is_file():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def sync_etf_metadata(
    db_path: str | Path | None = None,
    policy_path: str | Path | None = None,
) -> int:
    """Sincroniza de forma idempotente etf_metadata desde config/politica.yaml."""
    resolved_db = init_market_db(db_path)
    policy = _load_policy(policy_path)
    universo = policy.get("universo_etfs", [])
    moneda_base = str(policy.get("moneda_base", "USD")).upper()
    now_iso = datetime.now(timezone.utc).isoformat()

    rows = [
        (
            str(etf["ticker"]).upper(),
            str(etf.get("nombre", etf["ticker"])),
            str(etf.get("bloque", "nucleo")),
            str(etf.get("categoria", "")),
            str(etf.get("moneda", moneda_base)).upper(),
            float(etf.get("ter", 0.0)),
            now_iso,
        )
        for etf in universo
    ]
    if not rows:
        return 0

    with connect_sqlite(resolved_db, read_only=False) as conn:
        conn.executemany(
            """
            INSERT INTO etf_metadata (
                ticker, nombre, bloque, categoria, moneda, ter, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(ticker) DO UPDATE SET
                nombre = excluded.nombre,
                bloque = excluded.bloque,
                categoria = excluded.categoria,
                moneda = excluded.moneda,
                ter = excluded.ter,
                updated_at = excluded.updated_at
            """,
            rows,
        )
    return len(rows)


def upsert_prices(
    db_path: str | Path | None,
    rows: list[dict[str, Any]],
) -> dict[str, int]:
    """Inserta o actualiza precios diarios en market.db de forma idempotente."""
    resolved_db = init_market_db(db_path)
    if not rows:
        return {"inserted": 0, "updated": 0}

    inserted = 0
    updated = 0
    with connect_sqlite(resolved_db, read_only=False) as conn:
        for row in rows:
            ticker = str(row["ticker"]).upper()
            date_str = str(row["date"])[:10]
            close_val = float(row["close"])
            open_val = float(row.get("open", close_val))
            high_val = float(row.get("high", close_val))
            low_val = float(row.get("low", close_val))
            adj_close = float(row.get("adj_close", close_val))
            volume = float(row.get("volume", 0.0))
            currency = str(row.get("currency", "USD")).upper()
            source = str(row.get("source", "yfinance"))
            fetched_at = str(row.get("fetched_at") or datetime.now(timezone.utc).isoformat())

            existed = conn.execute(
                "SELECT 1 FROM prices_daily WHERE ticker = ? AND date = ?",
                (ticker, date_str),
            ).fetchone()

            conn.execute(
                """
                INSERT INTO prices_daily (
                    ticker, date, open, high, low, close, adj_close, volume, currency, source, fetched_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(ticker, date) DO UPDATE SET
                    open = excluded.open,
                    high = excluded.high,
                    low = excluded.low,
                    close = excluded.close,
                    adj_close = excluded.adj_close,
                    volume = excluded.volume,
                    currency = excluded.currency,
                    source = excluded.source,
                    fetched_at = excluded.fetched_at
                """,
                (
                    ticker,
                    date_str,
                    open_val,
                    high_val,
                    low_val,
                    close_val,
                    adj_close,
                    volume,
                    currency,
                    source,
                    fetched_at,
                ),
            )
            if existed:
                updated += 1
            else:
                inserted += 1

    return {"inserted": inserted, "updated": updated}


def upsert_fx_rates(
    db_path: str | Path | None,
    rows: list[dict[str, Any]],
) -> dict[str, int]:
    """Inserta o actualiza tipos de cambio FX en market.db de forma idempotente."""
    resolved_db = init_market_db(db_path)
    if not rows:
        return {"inserted": 0, "updated": 0}

    inserted = 0
    updated = 0
    with connect_sqlite(resolved_db, read_only=False) as conn:
        for row in rows:
            base_ccy = str(row["base_currency"]).upper()
            quote_ccy = str(row["quote_currency"]).upper()
            date_str = str(row["date"])[:10]
            rate = float(row["rate"])
            source = str(row.get("source", "yfinance"))
            fetched_at = str(row.get("fetched_at") or datetime.now(timezone.utc).isoformat())

            existed = conn.execute(
                """
                SELECT 1 FROM fx_rates
                WHERE base_currency = ? AND quote_currency = ? AND date = ?
                """,
                (base_ccy, quote_ccy, date_str),
            ).fetchone()

            conn.execute(
                """
                INSERT INTO fx_rates (base_currency, quote_currency, date, rate, source, fetched_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(base_currency, quote_currency, date) DO UPDATE SET
                    rate = excluded.rate,
                    source = excluded.source,
                    fetched_at = excluded.fetched_at
                """,
                (base_ccy, quote_ccy, date_str, rate, source, fetched_at),
            )
            if existed:
                updated += 1
            else:
                inserted += 1

    return {"inserted": inserted, "updated": updated}


def _configure_yfinance_cache(
    yf_module: Any,
    cache_dir: str | Path = DEFAULT_YF_CACHE_DIR,
) -> None:
    """Configura la caché de zonas horarias de yfinance dentro de /tmp (read_only: true)."""
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    setter = getattr(yf_module, "set_tz_cache_location", None)
    if callable(setter):
        setter(str(cache_path))


def _fetch_history_with_retries(
    yf_module: Any,
    symbol: str,
    period: str,
    *,
    max_retries: int = DEFAULT_MAX_RETRIES,
    base_backoff: float = 1.5,
    auto_adjust: bool = True,
) -> pd.DataFrame | None:
    """Descarga el historial de un símbolo con reintentos exponenciales ante errores."""
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            ticker_obj = yf_module.Ticker(symbol)
            try:
                hist = ticker_obj.history(period=period, auto_adjust=auto_adjust)
            except TypeError:
                hist = ticker_obj.history(period=period)
            if hist is not None and not hist.empty:
                return hist
            return None
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < max_retries:
                time.sleep(base_backoff * (2**attempt))

    if last_exc is not None:
        print(
            f"[sync-market] WARN | {symbol}: error tras {max_retries} intentos ({last_exc})"
        )
    return None


def _default_price_fetcher(
    tickers: list[str],
    period: str,
    *,
    request_delay: float = DEFAULT_REQUEST_DELAY,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> list[dict[str, Any]]:
    import yfinance as yf

    _configure_yfinance_cache(yf)

    rows: list[dict[str, Any]] = []
    for idx_t, ticker in enumerate(tickers):
        if idx_t > 0 and request_delay > 0:
            time.sleep(request_delay)

        candidates = (
            [f"{ticker}.L", ticker, f"{ticker}.DE"] if "." not in ticker else [ticker]
        )
        hist: pd.DataFrame | None = None
        for idx_c, yf_symbol in enumerate(candidates):
            if idx_c > 0 and request_delay > 0:
                time.sleep(request_delay)
            hist = _fetch_history_with_retries(
                yf,
                yf_symbol,
                period,
                max_retries=max_retries,
            )
            if hist is not None and not hist.empty:
                break

        if hist is None or hist.empty:
            print(f"[sync-market] WARN | {ticker}: sin datos históricos disponibles.")
            continue

        for idx, rec in hist.iterrows():
            close_raw = rec.get("Close")
            if pd.isna(close_raw):
                continue
            close_val = float(close_raw)
            open_raw = rec.get("Open")
            high_raw = rec.get("High")
            low_raw = rec.get("Low")
            adj_raw = rec.get("Adj Close")
            vol_raw = rec.get("Volume")
            rows.append(
                {
                    "ticker": ticker.upper(),
                    "date": idx.strftime("%Y-%m-%d"),
                    "open": close_val if pd.isna(open_raw) else float(open_raw),
                    "high": close_val if pd.isna(high_raw) else float(high_raw),
                    "low": close_val if pd.isna(low_raw) else float(low_raw),
                    "close": close_val,
                    "adj_close": close_val if pd.isna(adj_raw) else float(adj_raw),
                    "volume": 0.0 if pd.isna(vol_raw) else float(vol_raw),
                    "currency": "USD",
                    "source": "yfinance",
                }
            )
    return rows


def _default_fx_fetcher(
    pairs: list[tuple[str, str]],
    period: str,
    *,
    request_delay: float = DEFAULT_REQUEST_DELAY,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> list[dict[str, Any]]:
    import yfinance as yf

    _configure_yfinance_cache(yf)

    rows: list[dict[str, Any]] = []
    for idx_p, (base_ccy, quote_ccy) in enumerate(pairs):
        if idx_p > 0 and request_delay > 0:
            time.sleep(request_delay)

        base_u = base_ccy.upper()
        quote_u = quote_ccy.upper()
        direct_symbol = f"{base_u}{quote_u}=X"
        inverse = False

        hist = _fetch_history_with_retries(
            yf,
            direct_symbol,
            period,
            max_retries=max_retries,
        )
        if hist is None or hist.empty:
            if request_delay > 0:
                time.sleep(request_delay)
            inv_symbol = f"{quote_u}{base_u}=X"
            hist = _fetch_history_with_retries(
                yf,
                inv_symbol,
                period,
                max_retries=max_retries,
            )
            inverse = True

        if hist is None or hist.empty:
            print(f"[sync-market] WARN | FX {base_u}/{quote_u}: sin datos disponibles.")
            continue

        for idx, rec in hist.iterrows():
            close_raw = rec.get("Close")
            if pd.isna(close_raw):
                continue
            rate = float(close_raw)
            if rate <= 0:
                continue
            if inverse:
                rate = 1.0 / rate
            rows.append(
                {
                    "base_currency": base_u,
                    "quote_currency": quote_u,
                    "date": idx.strftime("%Y-%m-%d"),
                    "rate": rate,
                    "source": "yfinance",
                }
            )
    return rows


def sync_market(
    *,
    db_path: str | Path | None = None,
    policy_path: str | Path | None = None,
    tickers: list[str] | None = None,
    fx_pairs: list[tuple[str, str]] | None = None,
    period: str = "1mo",
    price_fetcher: Callable[[list[str], str], list[dict[str, Any]]] | None = None,
    fx_fetcher: Callable[[list[tuple[str, str]], str], list[dict[str, Any]]] | None = None,
) -> dict[str, int]:
    """Ejecuta sincronización completa e idempotente de market.db."""
    load_dotenv()
    resolved_db = init_market_db(db_path)
    etf_count = sync_etf_metadata(resolved_db, policy_path=policy_path)

    policy = _load_policy(policy_path)
    resolved_tickers = tickers or [
        str(etf["ticker"]).upper() for etf in policy.get("universo_etfs", [])
    ]
    resolved_pairs = fx_pairs if fx_pairs is not None else list(DEFAULT_FX_PAIRS)

    active_price_fetcher = price_fetcher or _default_price_fetcher
    active_fx_fetcher = fx_fetcher or _default_fx_fetcher

    price_rows = active_price_fetcher(resolved_tickers, period) if resolved_tickers else []
    fx_rows = active_fx_fetcher(resolved_pairs, period) if resolved_pairs else []

    p_stats = upsert_prices(resolved_db, price_rows)
    fx_stats = upsert_fx_rates(resolved_db, fx_rows)

    return {
        "etfs_synced": etf_count,
        "prices_inserted": p_stats["inserted"],
        "prices_updated": p_stats["updated"],
        "fx_inserted": fx_stats["inserted"],
        "fx_updated": fx_stats["updated"],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sincroniza precios históricos y FX en market.db de forma idempotente."
    )
    parser.add_argument("--db", default=None, help="Ruta a market.db.")
    parser.add_argument(
        "--policy",
        default=str(DEFAULT_POLICY_PATH),
        help="Ruta a config/politica.yaml.",
    )
    parser.add_argument(
        "--period",
        default="1mo",
        help="Ventana histórica para yfinance (ej. 5d, 1mo, 1y).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    stats = sync_market(db_path=args.db, policy_path=args.policy, period=args.period)
    print(
        "[sync-market] "
        f"etfs={stats['etfs_synced']} "
        f"prices(+{stats['prices_inserted']}/~{stats['prices_updated']}) "
        f"fx(+{stats['fx_inserted']}/~{stats['fx_updated']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
