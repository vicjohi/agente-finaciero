"""Capa analítica PostgreSQL + TimescaleDB: sincronización :ro, sentimiento y mapas de calor."""

from __future__ import annotations

import json
import os
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import yaml
from dotenv import load_dotenv

from src.db.schema import connect_sqlite, resolve_market_db_path
from src.engine.crowd_metrics import (
    DEFAULT_CROWD_WINDOW,
    compute_crowd_metrics,
    filter_point_in_time,
    is_finite_number,
    parse_iso_date,
)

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
    pw = password if password is not None else os.getenv("TIMESCALE_PASSWORD", "")
    if not str(pw).strip():
        raise ValueError(
            "TIMESCALE_PASSWORD es obligatorio para conectar a TimescaleDB (defínelo en .env o pasa password=...)."
        )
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


def _exec_schema_sql(pg_conn: Any, sql_text: str) -> None:
    if hasattr(pg_conn, "autocommit"):
        prev_autocommit = bool(pg_conn.autocommit)
        pg_conn.autocommit = True
        try:
            statements = [
                stmt.strip()
                for stmt in sql_text.split(";")
                if any(
                    line.strip() and not line.strip().startswith("--")
                    for line in stmt.splitlines()
                )
            ]
            with pg_conn.cursor() as cur:
                for stmt in statements:
                    cur.execute(stmt)
        finally:
            pg_conn.autocommit = prev_autocommit
    else:
        with pg_conn.cursor() as cur:
            cur.execute(sql_text)
        if hasattr(pg_conn, "commit"):
            pg_conn.commit()


def ensure_timescale_schema(
    dsn: str | None = None,
    *,
    sql_path: str | Path | None = None,
    conn: Any = None,
) -> None:
    """Aplica de forma idempotente el esquema de hypertables y vistas en TimescaleDB."""
    sql_text = load_init_sql(sql_path)
    if conn is not None:
        _exec_schema_sql(conn, sql_text)
        return

    with connect_timescale(dsn) as pg_conn:
        _exec_schema_sql(pg_conn, sql_text)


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


def _sqlite_table_exists(conn: Any, table_name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name = ?",
        (table_name,),
    ).fetchone()
    return row is not None


def filter_events_point_in_time(
    rows: Iterable[dict[str, Any]],
    *,
    as_of: date | datetime | str | None,
) -> list[dict[str, Any]]:
    """Filtra estrictamente eventos con ts/date <= as_of (sin sesgo de anticipación)."""
    if as_of is None:
        return list(rows)
    cutoff = parse_iso_date(as_of)
    kept: list[dict[str, Any]] = []
    for row in rows:
        raw_ts = row.get("ts") if row.get("ts") is not None else row.get("date")
        if parse_iso_date(raw_ts) <= cutoff:
            kept.append(row)
    return kept


def sync_market_sqlite_to_timescale(
    market_db: str | Path | None = None,
    *,
    dsn: str | None = None,
    rubros_path: str | Path | None = None,
    conn: Any = None,
    as_of: date | datetime | str | None = None,
    compute_crowd: bool = False,
    crowd_window: int = DEFAULT_CROWD_WINDOW,
    dry_run: bool = False,
) -> dict[str, int]:
    """Lee market.db en :ro y sincroniza precios, exógenas, masas y eventos a TimescaleDB."""
    resolved_market = resolve_market_db_path(market_db)
    if not resolved_market.is_file():
        raise FileNotFoundError(f"No existe market.db en '{resolved_market}'.")

    ticker_sector = build_ticker_sector_map(rubros_path)
    cutoff_iso = parse_iso_date(as_of).isoformat() if as_of is not None else None
    date_filter_sql = " WHERE date <= ?" if cutoff_iso is not None else ""
    date_filter_params: tuple[Any, ...] = (cutoff_iso,) if cutoff_iso is not None else ()

    with connect_sqlite(resolved_market, read_only=True) as sqlite_conn:
        price_rows = sqlite_conn.execute(
            f"""
            SELECT ticker, date, open, high, low, close, adj_close, volume, currency, source
            FROM prices_daily{date_filter_sql}
            ORDER BY date ASC, ticker ASC
            """,
            date_filter_params,
        ).fetchall()
        fx_rows = sqlite_conn.execute(
            f"""
            SELECT base_currency, quote_currency, date, rate, source
            FROM fx_rates{date_filter_sql}
            ORDER BY date ASC, base_currency ASC, quote_currency ASC
            """,
            date_filter_params,
        ).fetchall()

        exo_rows = (
            sqlite_conn.execute(
                f"""
                SELECT series_id, date, domain, value, unit, source
                FROM exogenous_series{date_filter_sql}
                ORDER BY date ASC, series_id ASC
                """,
                date_filter_params,
            ).fetchall()
            if _sqlite_table_exists(sqlite_conn, "exogenous_series")
            else []
        )
        crowd_rows = (
            sqlite_conn.execute(
                f"""
                SELECT sector, ticker, metric_name, date, score, raw_value, sample_size, source
                FROM crowd_sentiment{date_filter_sql}
                ORDER BY date ASC, sector ASC, ticker ASC, metric_name ASC
                """,
                date_filter_params,
            ).fetchall()
            if _sqlite_table_exists(sqlite_conn, "crowd_sentiment")
            else []
        )
        event_rows = (
            sqlite_conn.execute(
                f"""
                SELECT event_id, date, domain, region, sectors_json, severity,
                       sentiment_score, summary, source, metadata_json
                FROM event_catalysts{date_filter_sql}
                ORDER BY date ASC, event_id ASC
                """,
                date_filter_params,
            ).fetchall()
            if _sqlite_table_exists(sqlite_conn, "event_catalysts")
            else []
        )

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

    exo_map: dict[tuple[str, str], tuple[Any, ...]] = {}
    for r in fx_rows:
        ts_iso = _to_utc_ts(r["date"])
        sid = f"FX_{str(r['base_currency']).upper()}_{str(r['quote_currency']).upper()}"
        exo_map[(sid, ts_iso)] = (
            ts_iso,
            sid,
            "fx",
            float(r["rate"]),
            f"{str(r['base_currency']).upper()}/{str(r['quote_currency']).upper()}",
            str(r["source"] or "market_db"),
        )
    for r in exo_rows:
        ts_iso = _to_utc_ts(r["date"])
        sid = str(r["series_id"]).strip().upper()
        exo_map[(sid, ts_iso)] = (
            ts_iso,
            sid,
            str(r["domain"]).strip().lower(),
            float(r["value"]),
            str(r["unit"] or ""),
            str(r["source"] or "fred"),
        )
    exo_params = list(exo_map.values())

    crowd_map: dict[tuple[str, str, str, str], tuple[Any, ...]] = {}
    if compute_crowd and price_rows:
        prices_df = pd.DataFrame([dict(r) for r in price_rows])
        computed_rows = compute_crowd_metrics(
            prices_df,
            ticker_to_sector=ticker_sector,
            as_of=cutoff_iso,
            window=crowd_window,
        )
        for row in computed_rows:
            ts_iso = _to_utc_ts(row["date"])
            key = (row["sector"], row["ticker"], row["metric_name"], ts_iso)
            crowd_map[key] = (
                ts_iso,
                row["sector"],
                row["ticker"],
                row["metric_name"],
                float(row["score"]),
                float(row["raw_value"]) if row.get("raw_value") is not None else None,
                int(row.get("sample_size", 0)),
                str(row.get("source", "local_prices")),
            )

    for r in crowd_rows:
        ts_iso = _to_utc_ts(r["date"])
        sector = str(r["sector"]).strip()
        ticker = str(r["ticker"]).strip().upper() or "_SECTOR_"
        metric = str(r["metric_name"]).strip()
        crowd_map[(sector, ticker, metric, ts_iso)] = (
            ts_iso,
            sector,
            ticker,
            metric,
            float(r["score"]),
            float(r["raw_value"]) if r["raw_value"] is not None else None,
            int(r["sample_size"] or 0),
            str(r["source"] or "local"),
        )
    crowd_params = list(crowd_map.values())

    event_params = [
        (
            _to_utc_ts(r["date"]),
            str(r["event_id"]).strip(),
            str(r["domain"]).strip().lower(),
            str(r["region"] or "GLOBAL").strip().upper(),
            [str(s).strip() for s in json.loads(r["sectors_json"] or "[]") if str(s).strip()],
            float(r["severity"]),
            float(r["sentiment_score"]),
            str(r["summary"]).strip(),
            str(r["source"] or "rss").strip(),
            json.dumps(json.loads(r["metadata_json"] or "{}"), ensure_ascii=False, sort_keys=True),
        )
        for r in event_rows
    ]

    if dry_run:
        return {
            "prices_synced": len(price_params),
            "exogenous_synced": len(exo_params),
            "crowd_synced": len(crowd_params),
            "events_synced": len(event_params),
        }

    prices_synced = _execute_many_upsert(
        _UPSERT_SECTOR_PRICE_SQL, price_params, dsn=dsn, conn=conn
    )
    exo_synced = _execute_many_upsert(
        _UPSERT_EXOGENOUS_SQL, exo_params, dsn=dsn, conn=conn
    )
    crowd_synced = _execute_many_upsert(
        _UPSERT_CROWD_SENTIMENT_SQL, crowd_params, dsn=dsn, conn=conn
    )
    events_synced = _execute_many_upsert(
        _UPSERT_EVENT_CATALYST_SQL, event_params, dsn=dsn, conn=conn
    )
    return {
        "prices_synced": prices_synced,
        "exogenous_synced": exo_synced,
        "crowd_synced": crowd_synced,
        "events_synced": events_synced,
    }


def upsert_exogenous_series(
    rows: Iterable[dict[str, Any]],
    *,
    dsn: str | None = None,
    conn: Any = None,
    as_of: date | datetime | str | None = None,
) -> int:
    """Inserta o actualiza series exógenas en TimescaleDB con filtro point-in-time."""
    kept_rows, _ = filter_point_in_time(rows, as_of=as_of, date_key="ts")
    params: list[tuple[Any, ...]] = []
    for row in kept_rows:
        raw_ts = row.get("ts") if row.get("ts") is not None else row.get("date")
        val = row.get("value")
        if not is_finite_number(val):
            raise ValueError(f"Valor no finito en exogenous_series: {val!r}")
        params.append(
            (
                _to_utc_ts(raw_ts),
                str(row["series_id"]).strip().upper(),
                str(row.get("domain", "macro")).strip().lower(),
                float(val),
                str(row.get("unit", "")).strip(),
                str(row.get("source", "fred")).strip() or "fred",
            )
        )
    return _execute_many_upsert(_UPSERT_EXOGENOUS_SQL, params, dsn=dsn, conn=conn)


def upsert_crowd_sentiment(
    rows: Iterable[dict[str, Any]],
    *,
    dsn: str | None = None,
    conn: Any = None,
    as_of: date | datetime | str | None = None,
) -> int:
    """Inserta o actualiza métricas de comportamiento de masas en crowd_sentiment."""
    kept_rows, _ = filter_point_in_time(rows, as_of=as_of, date_key="ts")
    params: list[tuple[Any, ...]] = []
    for row in kept_rows:
        raw_ts = row.get("ts") if row.get("ts") is not None else row.get("date")
        score = row["score"]
        raw_val = row.get("raw_value")
        if not is_finite_number(score):
            raise ValueError(f"score no finito en crowd_sentiment: {score!r}")
        if raw_val is not None and not is_finite_number(raw_val):
            raise ValueError(f"raw_value no finito en crowd_sentiment: {raw_val!r}")
        params.append(
            (
                _to_utc_ts(raw_ts),
                str(row["sector"]).strip(),
                str(row.get("ticker", "_SECTOR_")).strip().upper() or "_SECTOR_",
                str(row["metric_name"]).strip(),
                float(score),
                float(raw_val) if raw_val is not None else None,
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
    as_of: date | datetime | str | None = None,
) -> int:
    """Inserta o actualiza eventos causales (políticos/climáticos/macro) en event_catalysts."""
    kept_rows = filter_events_point_in_time(rows, as_of=as_of)
    params: list[tuple[Any, ...]] = []
    for row in kept_rows:
        raw_ts = row.get("ts") if row.get("ts") is not None else row.get("date")
        sectors = [str(s).strip() for s in (row.get("sectors") or []) if str(s).strip()]
        metadata_json = json.dumps(row.get("metadata") or {}, ensure_ascii=False, sort_keys=True)
        params.append(
            (
                _to_utc_ts(raw_ts),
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
    as_of: date | datetime | str | None = None,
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
        "ret_60d",
        "rel_volume_20d",
        "sentiment_score",
        "events_30d",
    ]
    if prices_df.empty:
        return pd.DataFrame(columns=columns)

    cutoff = parse_iso_date(as_of) if as_of is not None else None
    df = prices_df.copy()
    df["ticker"] = df["ticker"].astype(str).str.upper()
    df["date"] = pd.to_datetime(df["date"])
    if cutoff is not None:
        df = df[df["date"].dt.date <= cutoff]
        if df.empty:
            return pd.DataFrame(columns=columns)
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
        s_df = sentiment_df.copy()
        if cutoff is not None:
            dt_col = "ts" if "ts" in s_df.columns else ("date" if "date" in s_df.columns else None)
            if dt_col is not None:
                s_df = s_df[s_df[dt_col].map(parse_iso_date) <= cutoff]
        if not s_df.empty:
            grouped_sent = s_df.groupby("sector")["score"].mean()
            sent_by_sector = {str(k): round(float(v), 6) for k, v in grouped_sent.items()}

    events_by_sector: dict[str, int] = {}
    if events_df is not None and not events_df.empty:
        ev = events_df.copy()
        if cutoff is not None:
            dt_col = "ts" if "ts" in ev.columns else ("date" if "date" in ev.columns else None)
            if dt_col is not None:
                ev = ev[ev[dt_col].map(parse_iso_date) <= cutoff]
        if not ev.empty:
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
                "ret_60d": _window_return(px_series, 60),
                "rel_volume_20d": rel_vol,
                "sentiment_score": sent_by_sector.get(sector),
                "events_30d": events_by_sector.get(sector, 0),
            }
        )

    out = pd.DataFrame(records, columns=columns)
    return out.sort_values(["sector", "ticker"]).reset_index(drop=True)


def load_analytics_frames_from_sqlite(
    market_db: str | Path | None = None,
    *,
    rubros_path: str | Path | None = None,
    as_of: date | datetime | str | None = None,
) -> dict[str, pd.DataFrame]:
    """Carga precios, exógenas, sentimiento y eventos desde market.db en :ro."""
    resolved_market = resolve_market_db_path(market_db)
    if not resolved_market.is_file():
        raise FileNotFoundError(f"No existe market.db en '{resolved_market}'.")

    ticker_sector = build_ticker_sector_map(rubros_path)
    cutoff_iso = parse_iso_date(as_of).isoformat() if as_of is not None else None
    date_sql = " WHERE date <= ?" if cutoff_iso is not None else ""
    date_params: tuple[Any, ...] = (cutoff_iso,) if cutoff_iso is not None else ()

    with connect_sqlite(resolved_market, read_only=True) as sqlite_conn:
        price_rows = (
            sqlite_conn.execute(
                f"""
                SELECT ticker, date, open, high, low, close, adj_close, volume, currency, source
                FROM prices_daily{date_sql}
                ORDER BY date ASC, ticker ASC
                """,
                date_params,
            ).fetchall()
            if _sqlite_table_exists(sqlite_conn, "prices_daily")
            else []
        )
        fx_rows = (
            sqlite_conn.execute(
                f"""
                SELECT base_currency, quote_currency, date, rate, source
                FROM fx_rates{date_sql}
                ORDER BY date ASC, base_currency ASC, quote_currency ASC
                """,
                date_params,
            ).fetchall()
            if _sqlite_table_exists(sqlite_conn, "fx_rates")
            else []
        )
        exo_rows = (
            sqlite_conn.execute(
                f"""
                SELECT series_id, date, domain, value, unit, source
                FROM exogenous_series{date_sql}
                ORDER BY date ASC, series_id ASC
                """,
                date_params,
            ).fetchall()
            if _sqlite_table_exists(sqlite_conn, "exogenous_series")
            else []
        )
        crowd_rows = (
            sqlite_conn.execute(
                f"""
                SELECT sector, ticker, metric_name, date, score, raw_value, sample_size, source
                FROM crowd_sentiment{date_sql}
                ORDER BY date ASC, sector ASC, ticker ASC, metric_name ASC
                """,
                date_params,
            ).fetchall()
            if _sqlite_table_exists(sqlite_conn, "crowd_sentiment")
            else []
        )
        event_rows = (
            sqlite_conn.execute(
                f"""
                SELECT event_id, date, domain, region, sectors_json, severity,
                       sentiment_score, summary, source, metadata_json
                FROM event_catalysts{date_sql}
                ORDER BY date ASC, event_id ASC
                """,
                date_params,
            ).fetchall()
            if _sqlite_table_exists(sqlite_conn, "event_catalysts")
            else []
        )

    price_records = [
        {
            "ticker": str(r["ticker"]).upper(),
            "sector": ticker_sector.get(str(r["ticker"]).upper(), "general"),
            "date": str(r["date"])[:10],
            "open": r["open"],
            "high": r["high"],
            "low": r["low"],
            "close": float(r["close"]),
            "adj_close": float(r["adj_close"]) if r["adj_close"] is not None else float(r["close"]),
            "volume": float(r["volume"] or 0.0),
            "currency": str(r["currency"] or "USD").upper(),
            "source": str(r["source"] or "market_db"),
        }
        for r in price_rows
    ]
    prices_df = pd.DataFrame(
        price_records,
        columns=[
            "ticker",
            "sector",
            "date",
            "open",
            "high",
            "low",
            "close",
            "adj_close",
            "volume",
            "currency",
            "source",
        ],
    )

    exo_dedup: dict[tuple[str, str], dict[str, Any]] = {}
    for r in fx_rows:
        sid = f"FX_{str(r['base_currency']).upper()}_{str(r['quote_currency']).upper()}"
        dt_str = str(r["date"])[:10]
        exo_dedup[(sid, dt_str)] = {
            "date": dt_str,
            "series_id": sid,
            "domain": "fx",
            "value": float(r["rate"]),
            "unit": f"{str(r['base_currency']).upper()}/{str(r['quote_currency']).upper()}",
            "source": str(r["source"] or "market_db"),
        }
    for r in exo_rows:
        sid = str(r["series_id"]).strip().upper()
        dt_str = str(r["date"])[:10]
        exo_dedup[(sid, dt_str)] = {
            "date": dt_str,
            "series_id": sid,
            "domain": str(r["domain"]).strip().lower(),
            "value": float(r["value"]),
            "unit": str(r["unit"] or ""),
            "source": str(r["source"] or "fred"),
        }
    exogenous_df = pd.DataFrame(
        list(exo_dedup.values()),
        columns=["date", "series_id", "domain", "value", "unit", "source"],
    )
    if not exogenous_df.empty:
        exogenous_df = exogenous_df.sort_values(["series_id", "date"]).reset_index(drop=True)

    sentiment_df = pd.DataFrame(
        [
            {
                "date": str(r["date"])[:10],
                "sector": str(r["sector"]).strip(),
                "ticker": str(r["ticker"]).strip().upper() or "_SECTOR_",
                "metric_name": str(r["metric_name"]).strip(),
                "score": float(r["score"]),
                "raw_value": float(r["raw_value"]) if r["raw_value"] is not None else None,
                "sample_size": int(r["sample_size"] or 0),
                "source": str(r["source"] or "local"),
            }
            for r in crowd_rows
        ],
        columns=["date", "sector", "ticker", "metric_name", "score", "raw_value", "sample_size", "source"],
    )

    events_df = pd.DataFrame(
        [
            {
                "event_id": str(r["event_id"]).strip(),
                "date": str(r["date"])[:10],
                "domain": str(r["domain"]).strip().lower(),
                "region": str(r["region"] or "GLOBAL").strip().upper(),
                "sectors": [str(s).strip() for s in json.loads(r["sectors_json"] or "[]") if str(s).strip()],
                "severity": float(r["severity"]),
                "sentiment_score": float(r["sentiment_score"]),
                "summary": str(r["summary"]).strip(),
                "source": str(r["source"] or "rss").strip(),
                "metadata": json.loads(r["metadata_json"] or "{}"),
            }
            for r in event_rows
        ],
        columns=[
            "event_id",
            "date",
            "domain",
            "region",
            "sectors",
            "severity",
            "sentiment_score",
            "summary",
            "source",
            "metadata",
        ],
    )

    return {
        "prices_df": prices_df,
        "exogenous_df": exogenous_df,
        "sentiment_df": sentiment_df,
        "events_df": events_df,
    }


def _cursor_fetchall_dicts(cur: Any, default_cols: list[str]) -> list[dict[str, Any]]:
    rows = cur.fetchall()
    cols = [d[0] for d in cur.description] if getattr(cur, "description", None) else default_cols
    out: list[dict[str, Any]] = []
    for row in rows:
        if isinstance(row, dict):
            out.append(dict(row))
        else:
            out.append(dict(zip(cols, row)))
    return out


def _query_timescale_frames(
    pg_conn: Any,
    *,
    cutoff_iso: str | None,
) -> dict[str, pd.DataFrame]:
    where_sql = " WHERE ts <= %s" if cutoff_iso is not None else ""
    params: tuple[Any, ...] = (f"{cutoff_iso}T23:59:59+00:00",) if cutoff_iso is not None else ()
    cutoff_date = parse_iso_date(cutoff_iso) if cutoff_iso is not None else None

    with pg_conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT ts, ticker, sector, open, high, low, close, adj_close, volume, currency, source
            FROM sector_prices{where_sql}
            ORDER BY ts ASC, ticker ASC
            """,
            params,
        )
        p_rows = _cursor_fetchall_dicts(
            cur,
            ["ts", "ticker", "sector", "open", "high", "low", "close", "adj_close", "volume", "currency", "source"],
        )

        cur.execute(
            f"""
            SELECT ts, series_id, domain, value, unit, source
            FROM exogenous_series{where_sql}
            ORDER BY ts ASC, series_id ASC
            """,
            params,
        )
        e_rows = _cursor_fetchall_dicts(
            cur, ["ts", "series_id", "domain", "value", "unit", "source"]
        )

        cur.execute(
            f"""
            SELECT ts, sector, ticker, metric_name, score, raw_value, sample_size, source
            FROM crowd_sentiment{where_sql}
            ORDER BY ts ASC, sector ASC, ticker ASC, metric_name ASC
            """,
            params,
        )
        s_rows = _cursor_fetchall_dicts(
            cur, ["ts", "sector", "ticker", "metric_name", "score", "raw_value", "sample_size", "source"]
        )

        cur.execute(
            f"""
            SELECT ts, event_id, domain, region, sectors, severity, sentiment_score, summary, source, metadata
            FROM event_catalysts{where_sql}
            ORDER BY ts ASC, event_id ASC
            """,
            params,
        )
        ev_rows = _cursor_fetchall_dicts(
            cur,
            ["ts", "event_id", "domain", "region", "sectors", "severity", "sentiment_score", "summary", "source", "metadata"],
        )

    def _within_cutoff(raw_ts: Any) -> str | None:
        dt = parse_iso_date(raw_ts)
        if cutoff_date is not None and dt > cutoff_date:
            return None
        return dt.isoformat()

    p_clean = []
    for r in p_rows:
        dt_str = _within_cutoff(r["ts"])
        if dt_str is None:
            continue
        p_clean.append(
            {
                "ticker": str(r["ticker"]).upper(),
                "sector": str(r.get("sector") or "general"),
                "date": dt_str,
                "open": r.get("open"),
                "high": r.get("high"),
                "low": r.get("low"),
                "close": float(r["close"]),
                "adj_close": float(r["adj_close"]) if r.get("adj_close") is not None else float(r["close"]),
                "volume": float(r.get("volume") or 0.0),
                "currency": str(r.get("currency") or "USD").upper(),
                "source": str(r.get("source") or "timescaledb"),
            }
        )

    e_clean = []
    for r in e_rows:
        dt_str = _within_cutoff(r["ts"])
        if dt_str is None:
            continue
        e_clean.append(
            {
                "date": dt_str,
                "series_id": str(r["series_id"]).strip().upper(),
                "domain": str(r.get("domain") or "macro").strip().lower(),
                "value": float(r["value"]),
                "unit": str(r.get("unit") or ""),
                "source": str(r.get("source") or "timescaledb"),
            }
        )

    s_clean = []
    for r in s_rows:
        dt_str = _within_cutoff(r["ts"])
        if dt_str is None:
            continue
        s_clean.append(
            {
                "date": dt_str,
                "sector": str(r["sector"]).strip(),
                "ticker": str(r.get("ticker") or "_SECTOR_").strip().upper(),
                "metric_name": str(r["metric_name"]).strip(),
                "score": float(r["score"]),
                "raw_value": float(r["raw_value"]) if r.get("raw_value") is not None else None,
                "sample_size": int(r.get("sample_size") or 0),
                "source": str(r.get("source") or "timescaledb"),
            }
        )

    ev_clean = []
    for r in ev_rows:
        dt_str = _within_cutoff(r["ts"])
        if dt_str is None:
            continue
        raw_sectors = r.get("sectors") or []
        if isinstance(raw_sectors, str):
            raw_sectors = json.loads(raw_sectors)
        raw_meta = r.get("metadata") or {}
        if isinstance(raw_meta, str):
            raw_meta = json.loads(raw_meta)
        ev_clean.append(
            {
                "event_id": str(r["event_id"]).strip(),
                "date": dt_str,
                "domain": str(r["domain"]).strip().lower(),
                "region": str(r.get("region") or "GLOBAL").strip().upper(),
                "sectors": [str(s).strip() for s in raw_sectors if str(s).strip()],
                "severity": float(r.get("severity") or 0.0),
                "sentiment_score": float(r.get("sentiment_score") or 0.0),
                "summary": str(r["summary"]).strip(),
                "source": str(r.get("source") or "rss").strip(),
                "metadata": raw_meta,
            }
        )

    return {
        "prices_df": pd.DataFrame(
            p_clean,
            columns=[
                "ticker",
                "sector",
                "date",
                "open",
                "high",
                "low",
                "close",
                "adj_close",
                "volume",
                "currency",
                "source",
            ],
        ),
        "exogenous_df": pd.DataFrame(
            e_clean,
            columns=["date", "series_id", "domain", "value", "unit", "source"],
        ),
        "sentiment_df": pd.DataFrame(
            s_clean,
            columns=["date", "sector", "ticker", "metric_name", "score", "raw_value", "sample_size", "source"],
        ),
        "events_df": pd.DataFrame(
            ev_clean,
            columns=[
                "event_id",
                "date",
                "domain",
                "region",
                "sectors",
                "severity",
                "sentiment_score",
                "summary",
                "source",
                "metadata",
            ],
        ),
    }


def load_analytics_frames_from_timescale(
    *,
    dsn: str | None = None,
    conn: Any = None,
    as_of: date | datetime | str | None = None,
) -> dict[str, pd.DataFrame]:
    """Carga precios, exógenas, sentimiento y eventos desde TimescaleDB con corte <= as_of."""
    cutoff_iso = parse_iso_date(as_of).isoformat() if as_of is not None else None
    if conn is not None:
        return _query_timescale_frames(conn, cutoff_iso=cutoff_iso)

    with connect_timescale(dsn) as pg_conn:
        return _query_timescale_frames(pg_conn, cutoff_iso=cutoff_iso)
