"""Esquemas SQLite, conexiones :ro y vistas multimoneda para market.db y personal.db."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_MARKET_DB = "/data/market/market.db"
DEFAULT_PERSONAL_DB = "/data/personal/personal.db"

_MARKET_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS etf_metadata (
    ticker TEXT PRIMARY KEY,
    nombre TEXT NOT NULL,
    bloque TEXT NOT NULL,
    categoria TEXT NOT NULL,
    moneda TEXT NOT NULL DEFAULT 'USD',
    ter REAL NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS prices_daily (
    ticker TEXT NOT NULL,
    date TEXT NOT NULL,
    open REAL,
    high REAL,
    low REAL,
    close REAL NOT NULL,
    adj_close REAL,
    volume REAL DEFAULT 0.0,
    currency TEXT NOT NULL DEFAULT 'USD',
    source TEXT NOT NULL DEFAULT 'yfinance',
    fetched_at TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (ticker, date)
);

CREATE INDEX IF NOT EXISTS idx_prices_daily_date
    ON prices_daily (date);

CREATE TABLE IF NOT EXISTS fx_rates (
    base_currency TEXT NOT NULL,
    quote_currency TEXT NOT NULL,
    date TEXT NOT NULL,
    rate REAL NOT NULL,
    source TEXT NOT NULL DEFAULT 'yfinance',
    fetched_at TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (base_currency, quote_currency, date)
);

CREATE INDEX IF NOT EXISTS idx_fx_rates_date
    ON fx_rates (date);

CREATE TABLE IF NOT EXISTS exogenous_series (
    series_id TEXT NOT NULL,
    date TEXT NOT NULL,
    domain TEXT NOT NULL,
    value REAL NOT NULL,
    unit TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT 'fred',
    PRIMARY KEY (series_id, date)
);

CREATE INDEX IF NOT EXISTS idx_exogenous_series_domain_date
    ON exogenous_series (domain, date);

CREATE TABLE IF NOT EXISTS crowd_sentiment (
    sector TEXT NOT NULL,
    ticker TEXT NOT NULL DEFAULT '_SECTOR_',
    metric_name TEXT NOT NULL,
    date TEXT NOT NULL,
    score REAL NOT NULL,
    raw_value REAL,
    sample_size INTEGER NOT NULL DEFAULT 0,
    source TEXT NOT NULL DEFAULT 'local',
    PRIMARY KEY (sector, ticker, metric_name, date)
);

CREATE INDEX IF NOT EXISTS idx_crowd_sentiment_sector_date
    ON crowd_sentiment (sector, date);

CREATE TABLE IF NOT EXISTS event_catalysts (
    event_id TEXT NOT NULL,
    date TEXT NOT NULL,
    domain TEXT NOT NULL,
    region TEXT NOT NULL DEFAULT 'GLOBAL',
    sectors_json TEXT NOT NULL DEFAULT '[]',
    severity REAL NOT NULL DEFAULT 0.0,
    sentiment_score REAL NOT NULL DEFAULT 0.0,
    summary TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'rss',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    PRIMARY KEY (event_id, date)
);

CREATE INDEX IF NOT EXISTS idx_event_catalysts_domain_date
    ON event_catalysts (domain, date);

CREATE VIEW IF NOT EXISTS v_exogenous_latest AS
SELECT
    e.series_id,
    e.date,
    e.domain,
    e.value,
    e.unit,
    e.source
FROM exogenous_series e
WHERE e.date = (
    SELECT MAX(e2.date)
    FROM exogenous_series e2
    WHERE e2.series_id = e.series_id
);

CREATE VIEW IF NOT EXISTS v_crowd_sentiment_latest AS
SELECT
    c.sector,
    c.ticker,
    c.metric_name,
    c.date,
    c.score,
    c.raw_value,
    c.sample_size,
    c.source
FROM crowd_sentiment c
WHERE c.date = (
    SELECT MAX(c2.date)
    FROM crowd_sentiment c2
    WHERE c2.sector = c.sector
      AND c2.ticker = c.ticker
      AND c2.metric_name = c.metric_name
);

CREATE VIEW IF NOT EXISTS v_event_catalysts AS
SELECT
    event_id,
    date,
    domain,
    region,
    sectors_json,
    severity,
    sentiment_score,
    summary,
    source,
    metadata_json
FROM event_catalysts;
"""

_PERSONAL_TABLES_SQL = """
CREATE TABLE IF NOT EXISTS accounts (
    account_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    account_type TEXT NOT NULL,
    currency TEXT NOT NULL DEFAULT 'USD',
    is_liquid INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS transactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tx_hash TEXT NOT NULL UNIQUE,
    date TEXT NOT NULL,
    account_id TEXT NOT NULL REFERENCES accounts(account_id),
    tx_type TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT '',
    ticker TEXT DEFAULT '',
    quantity REAL NOT NULL DEFAULT 0.0,
    price REAL NOT NULL DEFAULT 0.0,
    amount REAL NOT NULL,
    fee REAL NOT NULL DEFAULT 0.0,
    currency TEXT NOT NULL DEFAULT 'USD',
    description TEXT NOT NULL DEFAULT '',
    source_file TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_transactions_date
    ON transactions (date);

CREATE INDEX IF NOT EXISTS idx_transactions_type
    ON transactions (tx_type);

CREATE TABLE IF NOT EXISTS positions (
    account_id TEXT NOT NULL REFERENCES accounts(account_id),
    ticker TEXT NOT NULL,
    bloque TEXT NOT NULL DEFAULT 'nucleo',
    quantity REAL NOT NULL,
    avg_cost REAL NOT NULL DEFAULT 0.0,
    market_price REAL NOT NULL DEFAULT 0.0,
    currency TEXT NOT NULL DEFAULT 'USD',
    ter REAL NOT NULL DEFAULT 0.0,
    as_of_date TEXT NOT NULL,
    PRIMARY KEY (account_id, ticker)
);

CREATE TABLE IF NOT EXISTS cash_balances (
    account_id TEXT NOT NULL REFERENCES accounts(account_id),
    currency TEXT NOT NULL,
    balance REAL NOT NULL DEFAULT 0.0,
    as_of_date TEXT NOT NULL,
    PRIMARY KEY (account_id, currency)
);

CREATE TABLE IF NOT EXISTS budgets (
    category TEXT NOT NULL,
    monthly_limit REAL NOT NULL,
    currency TEXT NOT NULL DEFAULT 'USD',
    effective_from TEXT NOT NULL,
    PRIMARY KEY (category, effective_from)
);

CREATE TABLE IF NOT EXISTS fx_reference (
    currency TEXT NOT NULL,
    moneda_base TEXT NOT NULL,
    rate_to_base REAL NOT NULL,
    as_of_date TEXT NOT NULL,
    PRIMARY KEY (currency, moneda_base)
);
"""

_PERSONAL_VIEWS_SQL = """
CREATE VIEW IF NOT EXISTS v_gasto_mensual AS
SELECT
    substr(t.date, 1, 7) AS year_month,
    COALESCE(MAX(fx.moneda_base), 'USD') AS moneda_base,
    ROUND(SUM(ABS(t.amount) * COALESCE(fx.rate_to_base, 1.0)), 4) AS total_gasto_base,
    COUNT(*) AS num_movimientos
FROM transactions t
LEFT JOIN fx_reference fx
    ON fx.currency = t.currency
WHERE lower(t.tx_type) = 'expense'
GROUP BY substr(t.date, 1, 7);

CREATE VIEW IF NOT EXISTS v_flujo_caja_mensual AS
SELECT
    substr(t.date, 1, 7) AS year_month,
    COALESCE(MAX(fx.moneda_base), 'USD') AS moneda_base,
    ROUND(
        SUM(
            CASE
                WHEN lower(t.tx_type) IN ('income', 'dividend')
                THEN ABS(t.amount) * COALESCE(fx.rate_to_base, 1.0)
                ELSE 0.0
            END
        ),
        4
    ) AS ingresos_base,
    ROUND(
        SUM(
            CASE
                WHEN lower(t.tx_type) = 'expense'
                THEN ABS(t.amount) * COALESCE(fx.rate_to_base, 1.0)
                ELSE 0.0
            END
        ),
        4
    ) AS gastos_base,
    ROUND(
        SUM(
            CASE
                WHEN lower(t.tx_type) IN ('income', 'dividend')
                THEN ABS(t.amount) * COALESCE(fx.rate_to_base, 1.0)
                WHEN lower(t.tx_type) = 'expense'
                THEN -ABS(t.amount) * COALESCE(fx.rate_to_base, 1.0)
                ELSE 0.0
            END
        ),
        4
    ) AS ahorro_neto_base
FROM transactions t
LEFT JOIN fx_reference fx
    ON fx.currency = t.currency
GROUP BY substr(t.date, 1, 7);

CREATE VIEW IF NOT EXISTS v_posiciones AS
WITH pos_base AS (
    SELECT
        p.account_id,
        p.ticker,
        p.bloque,
        p.quantity,
        p.avg_cost,
        p.market_price,
        p.currency,
        p.ter,
        p.as_of_date,
        COALESCE(fx.rate_to_base, 1.0) AS rate_to_base,
        (p.quantity * p.market_price * COALESCE(fx.rate_to_base, 1.0)) AS valor_mercado_base,
        (p.quantity * p.avg_cost * COALESCE(fx.rate_to_base, 1.0)) AS costo_total_base
    FROM positions p
    LEFT JOIN fx_reference fx
        ON fx.currency = p.currency
    WHERE p.quantity > 0
),
totals AS (
    SELECT
        COALESCE(SUM(CASE WHEN bloque IN ('nucleo', 'satelites') THEN valor_mercado_base ELSE 0.0 END), 0.0) AS total_invertido_base,
        COALESCE(SUM(valor_mercado_base), 0.0) AS total_posiciones_base
    FROM pos_base
)
SELECT
    pb.account_id,
    pb.ticker,
    pb.bloque,
    pb.quantity,
    pb.avg_cost,
    pb.market_price,
    pb.currency,
    pb.ter,
    pb.as_of_date,
    ROUND(pb.valor_mercado_base, 4) AS valor_mercado_base,
    ROUND(pb.costo_total_base, 4) AS costo_total_base,
    CASE
        WHEN pb.bloque IN ('nucleo', 'satelites') AND t.total_invertido_base > 0
        THEN ROUND(pb.valor_mercado_base / t.total_invertido_base, 6)
        ELSE 0.0
    END AS peso_portafolio_invertido,
    CASE
        WHEN t.total_posiciones_base > 0
        THEN ROUND(pb.valor_mercado_base / t.total_posiciones_base, 6)
        ELSE 0.0
    END AS peso_total_posiciones
FROM pos_base pb
CROSS JOIN totals t;

CREATE VIEW IF NOT EXISTS v_pesos_bloque AS
WITH block_sums AS (
    SELECT
        bloque,
        SUM(valor_mercado_base) AS valor_base
    FROM v_posiciones
    GROUP BY bloque
),
totals AS (
    SELECT
        COALESCE(SUM(CASE WHEN bloque IN ('nucleo', 'satelites') THEN valor_base ELSE 0.0 END), 0.0) AS total_invertido_base,
        COALESCE(SUM(valor_base), 0.0) AS total_posiciones_base
    FROM block_sums
)
SELECT
    b.bloque,
    ROUND(b.valor_base, 4) AS valor_base,
    CASE
        WHEN b.bloque IN ('nucleo', 'satelites') AND t.total_invertido_base > 0
        THEN ROUND(b.valor_base / t.total_invertido_base, 6)
        ELSE 0.0
    END AS peso_portafolio_invertido,
    CASE
        WHEN t.total_posiciones_base > 0
        THEN ROUND(b.valor_base / t.total_posiciones_base, 6)
        ELSE 0.0
    END AS peso_total_posiciones
FROM block_sums b
CROSS JOIN totals t;

DROP VIEW IF EXISTS v_liquidez_meses;
CREATE VIEW v_liquidez_meses AS
WITH cash_liq AS (
    SELECT
        COALESCE(
            SUM(
                CASE
                    WHEN a.is_liquid = 1 THEN cb.balance * COALESCE(fx.rate_to_base, 1.0)
                    ELSE 0.0
                END
            ),
            0.0
        ) AS liquidez_efectivo_base,
        COALESCE(SUM(cb.balance * COALESCE(fx.rate_to_base, 1.0)), 0.0) AS efectivo_total_base
    FROM cash_balances cb
    JOIN accounts a
        ON a.account_id = cb.account_id
    LEFT JOIN fx_reference fx
        ON fx.currency = cb.currency
),
etf_liq AS (
    SELECT
        COALESCE(SUM(valor_mercado_base), 0.0) AS liquidez_etf_base
    FROM v_posiciones
    WHERE bloque = 'liquidez'
),
gasto_closed AS (
    SELECT year_month, total_gasto_base
    FROM v_gasto_mensual
    WHERE year_month < strftime('%Y-%m', 'now')
),
gasto_source AS (
    SELECT year_month, total_gasto_base
    FROM gasto_closed
    UNION ALL
    SELECT year_month, total_gasto_base
    FROM v_gasto_mensual
    WHERE NOT EXISTS (SELECT 1 FROM gasto_closed)
),
gasto_recent6 AS (
    SELECT
        total_gasto_base,
        ROW_NUMBER() OVER (ORDER BY total_gasto_base ASC) AS rn,
        COUNT(*) OVER () AS cnt
    FROM (
        SELECT total_gasto_base
        FROM gasto_source
        ORDER BY year_month DESC
        LIMIT 6
    )
),
gasto_hist AS (
    SELECT
        AVG(total_gasto_base) AS avg_gasto_base
    FROM gasto_recent6
    WHERE rn IN ((cnt + 1) / 2, (cnt + 2) / 2)
),
budget_fallback AS (
    SELECT
        COALESCE(SUM(b.monthly_limit * COALESCE(fx.rate_to_base, 1.0)), 0.0) AS budget_gasto_base
    FROM budgets b
    LEFT JOIN fx_reference fx
        ON fx.currency = b.currency
),
gasto_ref AS (
    SELECT
        CASE
            WHEN gh.avg_gasto_base IS NOT NULL AND gh.avg_gasto_base > 0 THEN gh.avg_gasto_base
            ELSE bf.budget_gasto_base
        END AS gasto_mensual_promedio_base
    FROM gasto_hist gh
    CROSS JOIN budget_fallback bf
)
SELECT
    ROUND(cl.liquidez_efectivo_base, 4) AS liquidez_efectivo_base,
    ROUND(el.liquidez_etf_base, 4) AS liquidez_etf_base,
    ROUND(cl.liquidez_efectivo_base + el.liquidez_etf_base, 4) AS liquidez_total_base,
    ROUND(cl.efectivo_total_base, 4) AS efectivo_total_base,
    ROUND(gr.gasto_mensual_promedio_base, 4) AS gasto_mensual_promedio_base,
    CASE
        WHEN gr.gasto_mensual_promedio_base > 0
        THEN ROUND((cl.liquidez_efectivo_base + el.liquidez_etf_base) / gr.gasto_mensual_promedio_base, 4)
        ELSE 0.0
    END AS meses_liquidez
FROM cash_liq cl
CROSS JOIN etf_liq el
CROSS JOIN gasto_ref gr;

CREATE VIEW IF NOT EXISTS v_patrimonio_consolidado AS
WITH pos_agg AS (
    SELECT
        COALESCE(SUM(CASE WHEN bloque = 'nucleo' THEN valor_mercado_base ELSE 0.0 END), 0.0) AS valor_nucleo_base,
        COALESCE(SUM(CASE WHEN bloque = 'satelites' THEN valor_mercado_base ELSE 0.0 END), 0.0) AS valor_satelites_base,
        COALESCE(SUM(CASE WHEN bloque = 'liquidez' THEN valor_mercado_base ELSE 0.0 END), 0.0) AS valor_liquidez_etf_base
    FROM v_posiciones
)
SELECT
    ROUND(pa.valor_nucleo_base, 4) AS valor_nucleo_base,
    ROUND(pa.valor_satelites_base, 4) AS valor_satelites_base,
    ROUND(pa.valor_liquidez_etf_base, 4) AS valor_liquidez_etf_base,
    lm.efectivo_total_base,
    ROUND(pa.valor_nucleo_base + pa.valor_satelites_base, 4) AS portafolio_invertido_base,
    ROUND(
        pa.valor_nucleo_base
        + pa.valor_satelites_base
        + pa.valor_liquidez_etf_base
        + lm.efectivo_total_base,
        4
    ) AS patrimonio_total_base,
    CASE
        WHEN (pa.valor_nucleo_base + pa.valor_satelites_base) > 0
        THEN ROUND(pa.valor_nucleo_base / (pa.valor_nucleo_base + pa.valor_satelites_base), 6)
        ELSE 0.0
    END AS peso_nucleo,
    CASE
        WHEN (pa.valor_nucleo_base + pa.valor_satelites_base) > 0
        THEN ROUND(pa.valor_satelites_base / (pa.valor_nucleo_base + pa.valor_satelites_base), 6)
        ELSE 0.0
    END AS peso_satelites,
    lm.meses_liquidez
FROM pos_agg pa
CROSS JOIN v_liquidez_meses lm;
"""


def resolve_market_db_path(db_path: str | Path | None = None) -> Path:
    raw = db_path or os.getenv("MARKET_DB") or DEFAULT_MARKET_DB
    return Path(raw)


def resolve_personal_db_path(db_path: str | Path | None = None) -> Path:
    raw = db_path or os.getenv("PERSONAL_DB") or DEFAULT_PERSONAL_DB
    return Path(raw)


def connect_sqlite(db_path: str | Path, *, read_only: bool = False) -> sqlite3.Connection:
    """Abre SQLite forzando journal_mode=DELETE en escritura o mode=ro en lectura."""
    path = Path(db_path)
    if read_only:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        return conn

    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    mode = str(conn.execute("PRAGMA journal_mode=DELETE;").fetchone()[0]).lower()
    if mode != "delete":
        conn.close()
        raise RuntimeError(f"Se esperaba journal_mode=delete en {path}, se obtuvo {mode}")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.row_factory = sqlite3.Row
    return conn


def init_market_db(db_path: str | Path | None = None) -> Path:
    """Inicializa de forma idempotente market.db con journal_mode=DELETE."""
    load_dotenv()
    resolved = resolve_market_db_path(db_path)
    with connect_sqlite(resolved, read_only=False) as conn:
        conn.executescript(_MARKET_SCHEMA_SQL)
        for tbl in ("prices_daily", "fx_rates"):
            cols = {str(r["name"]) for r in conn.execute(f"PRAGMA table_info({tbl});").fetchall()}
            if "fetched_at" not in cols:
                conn.execute(f"ALTER TABLE {tbl} ADD COLUMN fetched_at TEXT NOT NULL DEFAULT '';")
        conn.execute("PRAGMA journal_mode=DELETE;")
    return resolved


def init_personal_db(
    db_path: str | Path | None = None,
    *,
    moneda_base: str = "USD",
) -> Path:
    """Inicializa de forma idempotente personal.db y sus vistas multimoneda."""
    load_dotenv()
    resolved = resolve_personal_db_path(db_path)
    base_currency = moneda_base.strip().upper() or "USD"
    with connect_sqlite(resolved, read_only=False) as conn:
        conn.executescript(_PERSONAL_TABLES_SQL)
        existing_fx = conn.execute("SELECT COUNT(*) FROM fx_reference").fetchone()[0]
        if int(existing_fx) == 0:
            conn.execute(
                """
                INSERT OR IGNORE INTO fx_reference (currency, moneda_base, rate_to_base, as_of_date)
                VALUES (?, ?, 1.0, '1970-01-01')
                """,
                (base_currency, base_currency),
            )
        conn.executescript(_PERSONAL_VIEWS_SQL)
        conn.execute("PRAGMA journal_mode=DELETE;")
    return resolved
