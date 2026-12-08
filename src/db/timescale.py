"""Capa analítica PostgreSQL + TimescaleDB: sincronización :ro, sentimiento y mapas de calor."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import yaml
from dotenv import load_dotenv

from src.db.schema import connect_sqlite, resolve_market_db_path

DEFAULT_INIT_SQL_PATH = Path("sql/timescaledb/init.sql")
DEFAULT_RUBROS_PATH = Path("config/rubros.yaml")

_UPSERT_SECTOR_PRICE_SQL = """
INSERT INTO sector_prices (
    ts, ticker, sector, open, high, low, close, adj_close, volume, currency, source
)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (ticker, ts) DO UPDATE SET
    sector = EXCLUDED.sector,
    open = EXCLUDED.open,
    high = EXCLUDED.high,
    low = EXCLUDED.low,
    close = EXCLUDED.close,
    adj_close = EXCLUDED.adj_close,
    volume = EXCLUDED.volume,
    currency = EXCLUDED.currency,
    source = EXCLUDED.source
"""

_UPSERT_EXOGENOUS_SQL = """
INSERT INTO exogenous_series (ts, series_id, domain, value, unit, source)
VALUES (%s, %s, %s, %s, %s, %s)
ON CONFLICT (series_id, ts) DO UPDATE SET
    domain = EXCLUDED.domain,
    value = EXCLUDED.value,
    unit = EXCLUDED.unit,
    source = EXCLUDED.source
"""

_UPSERT_CROWD_SENTIMENT_SQL = """
INSERT INTO crowd_sentiment (
    ts, sector, ticker, metric_name, score, raw_value, sample_size, source
)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (sector, ticker, metric_name, ts) DO UPDATE SET
    score = EXCLUDED.score,
    raw_value = EXCLUDED.raw_value,
    sample_size = EXCLUDED.sample_size,
    source = EXCLUDED.source
"""

_UPSERT_EVENT_CATALYST_SQL = """
INSERT INTO event_catalysts (
    ts, event_id, domain, region, sectors, severity, sentiment_score, summary, source, metadata
)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
ON CONFLICT (event_id, ts) DO UPDATE SET
    domain = EXCLUDED.domain,
    region = EXCLUDED.region,
    sectors = EXCLUDED.sectors,
    severity = EXCLUDED.severity,
    sentiment_score = EXCLUDED.sentiment_score,
    summary = EXCLUDED.summary,
    source = EXCLUDED.source,
    metadata = EXCLUDED.metadata
"""


def build_timescale_dsn(
    *,
    host: str | None = None,
    port: int | str | None = None,
    dbname: str | None = None,
    user: str | None = None,
    password: str | None = None,
) -> str:
    """Construye la cadena DSN de PostgreSQL/TimescaleDB desde parámetros o entorno."""
    load_dotenv()
    explicit = os.getenv("TIMESCALE_DSN", "").strip()
    if explicit and all(v is None for v in (host, port, dbname, user, password)):
        return explicit

    h = host or os.getenv("TIMESCALE_HOST", "timescaledb")
    p = str(port or os.getenv("TIMESCALE_PORT", "5432"))
    db = dbname or os.getenv("TIMESCALE_DB", "fin_analytics")
    u = user or os.getenv("TIMESCALE_USER", "fin_agent")
    pw = password if password is not None else os.getenv("TIMESCALE_PASSWORD", "changeme_local_only")
    return f"postgresql://{u}:{pw}@{h}:{p}/{db}"


def load_init_sql(sql_path: str | Path | None = None) -> str:
    """Lee el archivo SQL de inicialización de TimescaleDB."""
    path = Path(sql_path or DEFAULT_INIT_SQL_PATH)
    if not path.is_file():
        raise FileNotFoundError(f"No existe el esquema TimescaleDB en '{path}'.")
    return path.read_text(encoding="utf-8")


def load_sector_catalog(rubros_path: str | Path | None = None) -> dict[str, Any]:
    """Carga el catálogo evolutivo de rubros desde config/rubros.yaml."""
    path = Path(rubros_path or DEFAULT_RUBROS_PATH)
    if not path.is_file():
        raise FileNotFoundError(f"No existe catálogo de rubros en '{path}'.")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict) or "rubros" not in data:
        raise ValueError(f"Estructura inválida en '{path}': falta clave 'rubros'.")
    return data


def build_ticker_sector_map(rubros_path: str | Path | None = None) -> dict[str, str]:
    """Devuelve un mapeo determinista TICKER -> sector desde config/rubros.yaml."""
    path = Path(rubros_path or DEFAULT_RUBROS_PATH)
    if not path.is_file():
        return {}
    catalog = load_sector_catalog(path)
    mapping: dict[str, str] = {}
    for sector_id, meta in (catalog.get("rubros") or {}).items():
        if not isinstance(meta, dict):
            continue
        for raw_ticker in meta.get("etfs_investigacion") or []:
            ticker = str(raw_ticker).strip().upper()
            if ticker and ticker not in mapping:
                mapping[ticker] = str(sector_id).strip()
    return mapping


def connect_timescale(dsn: str | None = None) -> Any:
    """Abre una conexión a PostgreSQL + TimescaleDB usando psycopg."""
    import psycopg

    resolved_dsn = dsn or build_timescale_dsn()
    return psycopg.connect(resolved_dsn)


def ensure_timescale_schema(
    dsn: str | None = None,
    *,
    sql_path: str | Path | None = None,
    conn: Any = None,
) -> None:
    """Aplica de forma idempotente el esquema de hypertables y vistas en TimescaleDB."""
    sql_text = load_init_sql(sql_path)
    if conn is not None:
        with conn.cursor() as cur:
            cur.execute(sql_text)
        if hasattr(conn, "commit"):
            conn.commit()
        return

    with connect_timescale(dsn) as pg_conn:
        with pg_conn.cursor() as cur:
            cur.execute(sql_text)
        pg_conn.commit()


def _to_utc_ts(raw_date: Any) -> str:
    txt = str(raw_date).strip()
    if len(txt) == 10:
        return f"{txt}T00:00:00+00:00"
    dt = datetime.fromisoformat(txt.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def _execute_many_upsert(
    sql: str,
    params: list[tuple[Any, ...]],
    *,
    dsn: str | None = None,
    conn: Any = None,
) -> int:
    if not params:
        return 0
    if conn is not None:
        with conn.cursor() as cur:
            cur.executemany(sql, params)
        if hasattr(conn, "commit"):
            conn.commit()
        return len(params)

    with connect_timescale(dsn) as pg_conn:
        with pg_conn.cursor() as cur:
            cur.executemany(sql, params)
        pg_conn.commit()
    return len(params)


def sync_market_sqlite_to_timescale(
    market_db: str | Path | None = None,
    *,
    dsn: str | None = None,
    rubros_path: str | Path | None = None,
    conn: Any = None,
    dry_run: bool = False,
) -> dict[str, int]:
    """Lee market.db en :ro y sincroniza precios y FX de forma idempotente a TimescaleDB."""
    resolved_market = resolve_market_db_path(market_db)
    if not resolved_market.is_file():
        raise FileNotFoundError(f"No existe market.db en '{resolved_market}'.")

    ticker_sector = build_ticker_sector_map(rubros_path)

    with connect_sqlite(resolved_market, read_only=True) as sqlite_conn:
        price_rows = sqlite_conn.execute(
            """
            SELECT ticker, date, open, high, low, close, adj_close, volume, currency, source
            FROM prices_daily
            ORDER BY date ASC, ticker ASC
            """
        ).fetchall()
        fx_rows = sqlite_conn.execute(
            """
            SELECT base_currency, quote_currency, date, rate, source
            FROM fx_rates
            ORDER BY date ASC, base_currency ASC, quote_currency ASC
            """
        ).fetchall()

    price_params = [
        (
            _to_utc_ts(r["date"]),
            str(r["ticker"]).upper(),
            ticker_sector.get(str(r["ticker"]).upper(), "general"),
            float(r["open"]) if r["open"] is not None else float(r["close"]),
            float(r["high"]) if r["high"] is not None else float(r["close"]),
            float(r["low"]) if r["low"] is not None else float(r["close"]),
            float(r["close"]),
            float(r["adj_close"]) if r["adj_close"] is not None else float(r["close"]),
            float(r["volume"] or 0.0),
            str(r["currency"] or "USD").upper(),
            str(r["source"] or "market_db"),
        )
        for r in price_rows
    ]

    fx_params = [
        (
            _to_utc_ts(r["date"]),
            f"FX_{str(r['base_currency']).upper()}_{str(r['quote_currency']).upper()}",
            "fx",
            float(r["rate"]),
            f"{str(r['base_currency']).upper()}/{str(r['quote_currency']).upper()}",
            str(r["source"] or "market_db"),
        )
        for r in fx_rows
    ]

    if dry_run:
        return {
            "prices_synced": len(price_params),
            "exogenous_synced": len(fx_params),
        }

    prices_synced = _execute_many_upsert(
        _UPSERT_SECTOR_PRICE_SQL, price_params, dsn=dsn, conn=conn
    )
    exo_synced = _execute_many_upsert(
        _UPSERT_EXOGENOUS_SQL, fx_params, dsn=dsn, conn=conn
    )
    return {
        "prices_synced": prices_synced,
        "exogenous_synced": exo_synced,
    }


def upsert_crowd_sentiment(
    rows: Iterable[dict[str, Any]],
    *,
    dsn: str | None = None,
    conn: Any = None,
) -> int:
    """Inserta o actualiza métricas de comportamiento de masas en crowd_sentiment."""
    params: list[tuple[Any, ...]] = []
    for row in rows:
        params.append(
            (
                _to_utc_ts(row["ts"]),
                str(row["sector"]).strip(),
                str(row.get("ticker", "_SECTOR_")).strip().upper() or "_SECTOR_",
                str(row["metric_name"]).strip(),
                float(row["score"]),
                float(row["raw_value"]) if row.get("raw_value") is not None else None,
                int(row.get("sample_size", 0)),
                str(row.get("source", "local")).strip(),
            )
        )
    return _execute_many_upsert(_UPSERT_CROWD_SENTIMENT_SQL, params, dsn=dsn, conn=conn)


def upsert_event_catalysts(
    rows: Iterable[dict[str, Any]],
    *,
    dsn: str | None = None,
    conn: Any = None,
) -> int:
    """Inserta o actualiza eventos causales (políticos/climáticos/macro) en event_catalysts."""
    params: list[tuple[Any, ...]] = []
    for row in rows:
        sectors = [str(s).strip() for s in (row.get("sectors") or []) if str(s).strip()]
        metadata_json = json.dumps(row.get("metadata") or {}, ensure_ascii=False, sort_keys=True)
        params.append(
            (
                _to_utc_ts(row["ts"]),
                str(row["event_id"]).strip(),
                str(row["domain"]).strip().lower(),
                str(row.get("region", "GLOBAL")).strip().upper(),
                sectors,
                float(row.get("severity", 0.0)),
                float(row.get("sentiment_score", 0.0)),
                str(row["summary"]).strip(),
                str(row.get("source", "rss")).strip(),
                metadata_json,
            )
        )
    return _execute_many_upsert(_UPSERT_EVENT_CATALYST_SQL, params, dsn=dsn, conn=conn)


def _window_return(series: pd.Series, lag: int) -> float | None:
    if len(series) <= lag:
        return None
    prev = float(series.iloc[-(lag + 1)])
    curr = float(series.iloc[-1])
    if prev <= 0:
        return None
    return round((curr / prev) - 1.0, 6)


def compute_sector_heatmap_dataframe(
    prices_df: pd.DataFrame,
    *,
    sentiment_df: pd.DataFrame | None = None,
    events_df: pd.DataFrame | None = None,
    ticker_to_sector: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Calcula determinísticamente la tabla de mapa de calor multi-rubro para análisis o UI."""
    columns = [
        "sector",
        "ticker",
        "as_of_date",
        "last_close",
        "ret_1d",
        "ret_5d",
        "ret_20d",
        "rel_volume_20d",
        "sentiment_score",
        "events_30d",
    ]
    if prices_df.empty:
        return pd.DataFrame(columns=columns)

    df = prices_df.copy()
    df["ticker"] = df["ticker"].astype(str).str.upper()
    df["date"] = pd.to_datetime(df["date"])
    if "sector" not in df.columns:
        sector_map = ticker_to_sector or {}
        df["sector"] = df["ticker"].map(lambda t: sector_map.get(t, "general"))
    if "adj_close" in df.columns:
        df["px"] = df["adj_close"].fillna(df["close"]).astype(float)
    else:
        df["px"] = df["close"].astype(float)
    df["volume"] = df["volume"].fillna(0.0).astype(float) if "volume" in df.columns else 0.0
    df = df.sort_values(["ticker", "date"])

    sent_by_sector: dict[str, float] = {}
    if sentiment_df is not None and not sentiment_df.empty:
        grouped_sent = sentiment_df.groupby("sector")["score"].mean()
        sent_by_sector = {str(k): round(float(v), 6) for k, v in grouped_sent.items()}

    events_by_sector: dict[str, int] = {}
    if events_df is not None and not events_df.empty:
        ev = events_df.copy()
        if "sector" in ev.columns:
            counts = ev.groupby("sector").size()
            events_by_sector = {str(k): int(v) for k, v in counts.items()}
        elif "sectors" in ev.columns:
            exploded = ev.explode("sectors").dropna(subset=["sectors"])
            counts = exploded.groupby("sectors").size()
            events_by_sector = {str(k): int(v) for k, v in counts.items()}

    records: list[dict[str, Any]] = []
    for ticker, grp in df.groupby("ticker", sort=True):
        grp = grp.sort_values("date")
        sector = str(grp["sector"].iloc[-1])
        px_series = grp["px"].reset_index(drop=True)
        vol_series = grp["volume"].reset_index(drop=True)
        vol_tail = vol_series.tail(20)
        vol_mean = float(vol_tail.mean()) if len(vol_tail) > 0 else 0.0
        rel_vol = round(float(vol_series.iloc[-1]) / vol_mean, 6) if vol_mean > 0 else None

        records.append(
            {
                "sector": sector,
                "ticker": str(ticker),
                "as_of_date": grp["date"].iloc[-1].strftime("%Y-%m-%d"),
                "last_close": round(float(px_series.iloc[-1]), 6),
                "ret_1d": _window_return(px_series, 1),
                "ret_5d": _window_return(px_series, 5),
                "ret_20d": _window_return(px_series, 20),
                "rel_volume_20d": rel_vol,
                "sentiment_score": sent_by_sector.get(sector),
                "events_30d": events_by_sector.get(sector, 0),
            }
        )

    out = pd.DataFrame(records, columns=columns)
    return out.sort_values(["sector", "ticker"]).reset_index(drop=True)
