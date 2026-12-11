"""Sincronización multi-fuente (yfinance + EODHD + Twelve Data + BCRP) con validación cruzada."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

from dotenv import load_dotenv

from src.data.providers import (
    DEFAULT_MERCADOS_PATH,
    _period_to_start_end,
    fetch_bcrp_fx,
    fetch_eodhd_prices,
    fetch_stooq_fx,
    fetch_stooq_prices,
    fetch_twelvedata_fx,
    fetch_twelvedata_prices,
    fetch_with_fallback_and_validate,
    fetch_yfinance_fx,
    fetch_yfinance_prices,
    filter_open_market_intraday_rows,
    load_markets_config,
)
from src.db.journal import log_data_health_event
from src.db.schema import connect_sqlite, init_market_db
from src.jobs.sync_market import (
    DEFAULT_POLICY_PATH,
    sync_etf_metadata,
    upsert_fx_rates,
    upsert_prices,
)


def _fetch_price_from_source(
    ticker: str,
    cfg: dict[str, Any],
    src: dict[str, Any],
    *,
    period: str,
) -> list[dict[str, Any]]:
    provider = str(src.get("provider", "")).strip().lower()
    symbol = str(src.get("symbol", "")).strip()
    expected_ccy = str(cfg.get("currency", "USD"))
    scale = float(cfg.get("scale", 1.0))

    if provider == "yfinance":
        return fetch_yfinance_prices(
            symbol,
            ticker=ticker,
            period=period,
            expected_currency=expected_ccy,
            scale=scale,
        )
    if provider == "eodhd":
        start_d, end_d = _period_to_start_end(period)
        return fetch_eodhd_prices(
            symbol,
            ticker=ticker,
            start_date=start_d,
            end_date=end_d,
            currency=expected_ccy,
            scale=scale,
        )
    if provider == "twelvedata":
        out_map = {"5d": 10, "1mo": 35, "3mo": 95, "6mo": 190, "1y": 370, "max": 5000}
        return fetch_twelvedata_prices(
            symbol,
            ticker=ticker,
            outputsize=out_map.get(str(period).lower(), 35),
            currency=expected_ccy,
            scale=scale,
        )
    if provider == "stooq":
        return fetch_stooq_prices(
            symbol,
            ticker=ticker,
            currency=expected_ccy,
            scale=scale,
        )
    raise ValueError(f"Proveedor de precios desconocido: {provider!r}")


def _fetch_fx_from_source(
    base_ccy: str,
    quote_ccy: str,
    src: dict[str, Any],
    *,
    period: str,
) -> list[dict[str, Any]]:
    provider = str(src.get("provider", "")).strip().lower()
    invert = bool(src.get("invert", False))

    if provider == "bcrp":
        start_date, end_date = _period_to_start_end(period)
        series_code = str(src.get("series", "")).strip()
        return fetch_bcrp_fx(
            series_code,
            start_date=start_date,
            end_date=end_date,
            base_currency=base_ccy,
            quote_currency=quote_ccy,
            invert=invert,
        )
    if provider == "yfinance":
        symbol = str(src.get("symbol", "")).strip()
        return fetch_yfinance_fx(
            symbol,
            base_currency=base_ccy,
            quote_currency=quote_ccy,
            period=period,
            invert=invert,
        )
    if provider == "twelvedata":
        symbol = str(src.get("symbol", "")).strip()
        return fetch_twelvedata_fx(
            symbol,
            base_currency=base_ccy,
            quote_currency=quote_ccy,
            invert=invert,
        )
    if provider == "stooq":
        symbol = str(src.get("symbol", "")).strip()
        return fetch_stooq_fx(
            symbol,
            base_currency=base_ccy,
            quote_currency=quote_ccy,
            invert=invert,
        )
    raise ValueError(f"Proveedor FX desconocido: {provider!r}")


def _needs_adj_full_resync(
    db_path: Path,
    ticker: str,
    new_rows: list[dict[str, Any]],
    *,
    tol: float = 0.001,
) -> bool:
    """Detecta si el factor adj_close/close de una descarga parcial difiere del histórico guardado."""
    if not new_rows or not db_path.is_file():
        return False
    by_date = {
        str(r["date"])[:10]: r
        for r in new_rows
        if r.get("date") and float(r.get("close") or 0.0) > 0 and float(r.get("adj_close") or 0.0) > 0
    }
    if not by_date:
        return False
    min_d = min(by_date.keys())
    max_d = max(by_date.keys())
    with connect_sqlite(db_path, read_only=True) as conn:
        existing = conn.execute(
            """
            SELECT date, close, adj_close
            FROM prices_daily
            WHERE ticker = ? AND date >= ? AND date <= ?
            ORDER BY date ASC
            LIMIT 1
            """,
            (ticker.upper(), min_d, max_d),
        ).fetchone()
    if existing is None:
        return False
    old_close = float(existing["close"] or 0.0)
    old_adj = float(existing["adj_close"] or 0.0)
    if old_close <= 0 or old_adj <= 0:
        return False
    match_new = by_date.get(str(existing["date"])[:10])
    if match_new is None:
        return False
    new_close = float(match_new["close"])
    new_adj = float(match_new["adj_close"])
    if new_close <= 0 or new_adj <= 0:
        return False
    old_ratio = old_adj / old_close
    new_ratio = new_adj / new_close
    return abs(new_ratio - old_ratio) / max(old_ratio, 1e-12) > tol


def sync_market_multi(
    *,
    db_path: str | Path | None = None,
    mercados_path: str | Path | None = None,
    policy_path: str | Path | None = None,
    journal_db: str | Path | None = None,
    tickers: list[str] | None = None,
    fx_pairs: list[tuple[str, str]] | None = None,
    period: str = "1mo",
    cross_validate: bool = True,
    filter_intraday: bool = True,
    now_utc: datetime | None = None,
    price_source_fetcher: Callable[[str, dict[str, Any], dict[str, Any], str], list[dict[str, Any]]]
    | None = None,
    fx_source_fetcher: Callable[[str, str, dict[str, Any], str], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Sincroniza precios y FX en market.db usando respaldo multi-fuente y control de divergencia."""
    load_dotenv()
    resolved_db = init_market_db(db_path)
    etf_count = sync_etf_metadata(resolved_db, policy_path=policy_path or DEFAULT_POLICY_PATH)
    cfg = load_markets_config(mercados_path or DEFAULT_MERCADOS_PATH)
    threshold_pct = float(cfg.get("divergence_threshold_pct", 0.02))

    etf_map = {str(k).upper(): v for k, v in (cfg.get("etfs") or {}).items()}
    selected_tickers = (
        [str(t).strip().upper() for t in tickers if str(t).strip()]
        if tickers is not None
        else sorted(etf_map.keys())
    )

    fx_map = cfg.get("fx") or {}
    if fx_pairs is not None:
        selected_fx = [(b.upper(), q.upper()) for b, q in fx_pairs]
    else:
        selected_fx = []
        for pair_key, pair_cfg in fx_map.items():
            base_u = str(pair_cfg.get("base_currency") or str(pair_key).split("/")[0]).upper()
            quote_u = str(pair_cfg.get("quote_currency") or str(pair_key).split("/")[1]).upper()
            selected_fx.append((base_u, quote_u))

    all_price_rows: list[dict[str, Any]] = []
    all_fx_rows: list[dict[str, Any]] = []
    sources_used: dict[str, str] = {}
    warnings: list[str] = []
    divergent_skipped: list[str] = []
    uncontrasted: list[str] = []
    adj_resynced: list[str] = []

    for ticker in selected_tickers:
        etf_cfg = etf_map.get(ticker)
        if not etf_cfg:
            warnings.append(f"{ticker}: no configurado en config/mercados.yaml")
            continue
        sources = list(etf_cfg.get("sources") or [])
        exchange = str(etf_cfg.get("exchange") or "NYSE")

        def _run_price_src(src: dict[str, Any], target_period: str = period) -> list[dict[str, Any]]:
            raw_rows = (
                price_source_fetcher(ticker, etf_cfg, src, target_period)
                if price_source_fetcher is not None
                else _fetch_price_from_source(ticker, etf_cfg, src, period=target_period)
            )
            if filter_intraday and raw_rows:
                filtered_rows, _ = filter_open_market_intraday_rows(
                    raw_rows, exchange=exchange, now_utc=now_utc
                )
                return filtered_rows
            return raw_rows

        res = fetch_with_fallback_and_validate(
            sources,
            _run_price_src,
            value_key="close",
            threshold_pct=threshold_pct,
            cross_validate=cross_validate,
        )
        for w in res["warnings"]:
            warnings.append(f"{ticker}: {w}")
        if res["skipped_divergence"]:
            divergent_skipped.append(ticker)
        elif res["rows"]:
            chosen_rows = res["rows"]
            if res.get("contrast_status") == "SIN_CONTRASTE":
                uncontrasted.append(ticker)
            if str(period).lower() != "max" and _needs_adj_full_resync(
                resolved_db, ticker, chosen_rows
            ):
                full_rows = _run_price_src(
                    next(
                        (s for s in sources if str(s.get("provider")) == res.get("selected_source")),
                        sources[0],
                    ),
                    target_period="max",
                )
                if full_rows:
                    chosen_rows = full_rows
                    adj_resynced.append(ticker)
            all_price_rows.extend(chosen_rows)
            if res["selected_source"]:
                sources_used[ticker] = str(res["selected_source"])

    for base_ccy, quote_ccy in selected_fx:
        pair_label = f"{base_ccy}/{quote_ccy}"
        pair_cfg = fx_map.get(pair_label)
        if not pair_cfg:
            warnings.append(f"FX {pair_label}: no configurado en config/mercados.yaml")
            continue
        sources = list(pair_cfg.get("sources") or [])

        def _run_fx_src(src: dict[str, Any]) -> list[dict[str, Any]]:
            if fx_source_fetcher is not None:
                return fx_source_fetcher(base_ccy, quote_ccy, src, period)
            return _fetch_fx_from_source(base_ccy, quote_ccy, src, period=period)

        res = fetch_with_fallback_and_validate(
            sources,
            _run_fx_src,
            value_key="rate",
            threshold_pct=threshold_pct,
            cross_validate=cross_validate,
        )
        for w in res["warnings"]:
            warnings.append(f"FX {pair_label}: {w}")
        if res["skipped_divergence"]:
            divergent_skipped.append(pair_label)
        elif res["rows"]:
            if res.get("contrast_status") == "SIN_CONTRASTE":
                uncontrasted.append(pair_label)
            all_fx_rows.extend(res["rows"])
            if res["selected_source"]:
                sources_used[pair_label] = str(res["selected_source"])

    p_stats = upsert_prices(resolved_db, all_price_rows)
    fx_stats = upsert_fx_rates(resolved_db, all_fx_rows)

    if journal_db is not None:
        for div_ticker in divergent_skipped:
            log_data_health_event(
                journal_db,
                source_job="sync_market_multi",
                status="DIVERGENCE_SKIPPED",
                ticker=div_ticker,
                details={"warnings": [w for w in warnings if w.startswith(f"{div_ticker}:") or w.startswith(f"FX {div_ticker}:")]},
            )
        if uncontrasted:
            log_data_health_event(
                journal_db,
                source_job="sync_market_multi",
                status="SIN_CONTRASTE",
                ticker=",".join(uncontrasted[:10]),
                details={"uncontrasted": uncontrasted},
            )
        log_data_health_event(
            journal_db,
            source_job="sync_market_multi",
            status="WARN" if (warnings or uncontrasted) else "OK",
            ticker="",
            details={
                "prices_inserted": p_stats["inserted"],
                "prices_updated": p_stats["updated"],
                "fx_inserted": fx_stats["inserted"],
                "fx_updated": fx_stats["updated"],
                "divergent_skipped": divergent_skipped,
                "uncontrasted": uncontrasted,
                "adj_resynced": adj_resynced,
                "warnings": warnings,
            },
        )

    return {
        "etfs_synced": etf_count,
        "prices_inserted": p_stats["inserted"],
        "prices_updated": p_stats["updated"],
        "fx_inserted": fx_stats["inserted"],
        "fx_updated": fx_stats["updated"],
        "sources_used": sources_used,
        "divergent_skipped": divergent_skipped,
        "uncontrasted": uncontrasted,
        "adj_resynced": adj_resynced,
        "warnings": warnings,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sincronización multi-fuente (yfinance + stooq + BCRP) para market.db."
    )
    parser.add_argument("--db", default=None, help="Ruta a market.db.")
    parser.add_argument(
        "--mercados",
        default=str(DEFAULT_MERCADOS_PATH),
        help="Ruta a config/mercados.yaml.",
    )
    parser.add_argument(
        "--policy",
        default=str(DEFAULT_POLICY_PATH),
        help="Ruta a config/politica.yaml.",
    )
    parser.add_argument(
        "--journal-db",
        default=None,
        help="Ruta opcional a journal.db para registrar eventos en data_health_log.",
    )
    parser.add_argument("--period", default="1mo", help="Ventana histórica (5d, 1mo, 1y, max).")
    parser.add_argument(
        "--tickers",
        default=None,
        help="Lista opcional de tickers separados por coma.",
    )
    parser.add_argument(
        "--no-cross-validate",
        action="store_true",
        help="Desactiva validación cruzada entre proveedor primario y secundario.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    tickers = (
        [t.strip().upper() for t in str(args.tickers).split(",") if t.strip()]
        if args.tickers
        else None
    )
    stats = sync_market_multi(
        db_path=args.db,
        mercados_path=args.mercados,
        policy_path=args.policy,
        journal_db=args.journal_db,
        tickers=tickers,
        period=args.period,
        cross_validate=not args.no_cross_validate,
    )
    print(
        "[sync-market-multi] "
        f"etfs={stats['etfs_synced']} "
        f"prices(+{stats['prices_inserted']}/~{stats['prices_updated']}) "
        f"fx(+{stats['fx_inserted']}/~{stats['fx_updated']}) "
        f"divergent_skipped={len(stats['divergent_skipped'])}"
    )
    for warn in stats["warnings"]:
        print(f"[sync-market-multi] WARN | {warn}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
