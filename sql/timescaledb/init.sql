-- Capa analítica PostgreSQL + TimescaleDB para fin-agent (Docker propio, costo $0).
-- Regla de privacidad: personal.db NUNCA se replica aquí.

CREATE EXTENSION IF NOT EXISTS timescaledb;

CREATE TABLE IF NOT EXISTS sector_prices (
    ts TIMESTAMPTZ NOT NULL,
    ticker TEXT NOT NULL,
    sector TEXT NOT NULL DEFAULT 'general',
    open DOUBLE PRECISION,
    high DOUBLE PRECISION,
    low DOUBLE PRECISION,
    close DOUBLE PRECISION NOT NULL,
    adj_close DOUBLE PRECISION,
    volume DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    currency TEXT NOT NULL DEFAULT 'USD',
    source TEXT NOT NULL DEFAULT 'market_db',
    PRIMARY KEY (ticker, ts)
);

SELECT create_hypertable('sector_prices', 'ts', if_not_exists => TRUE);
CREATE INDEX IF NOT EXISTS idx_sector_prices_sector_ts
    ON sector_prices (sector, ts DESC);

CREATE TABLE IF NOT EXISTS exogenous_series (
    ts TIMESTAMPTZ NOT NULL,
    series_id TEXT NOT NULL,
    domain TEXT NOT NULL, -- macro | clima | fx | commodity | volatilidad
    value DOUBLE PRECISION NOT NULL,
    unit TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT 'fred',
    PRIMARY KEY (series_id, ts)
);

SELECT create_hypertable('exogenous_series', 'ts', if_not_exists => TRUE);
CREATE INDEX IF NOT EXISTS idx_exogenous_series_domain_ts
    ON exogenous_series (domain, ts DESC);

CREATE TABLE IF NOT EXISTS crowd_sentiment (
    ts TIMESTAMPTZ NOT NULL,
    sector TEXT NOT NULL,
    ticker TEXT NOT NULL DEFAULT '_SECTOR_',
    metric_name TEXT NOT NULL, -- fear_greed | put_call | breadth | flow_zscore | nlp_sentiment
    score DOUBLE PRECISION NOT NULL, -- normalizado [-1.0, +1.0]
    raw_value DOUBLE PRECISION,
    sample_size INTEGER NOT NULL DEFAULT 0,
    source TEXT NOT NULL DEFAULT 'local',
    PRIMARY KEY (sector, ticker, metric_name, ts)
);

SELECT create_hypertable('crowd_sentiment', 'ts', if_not_exists => TRUE);
CREATE INDEX IF NOT EXISTS idx_crowd_sentiment_sector_ts
    ON crowd_sentiment (sector, ts DESC);

CREATE TABLE IF NOT EXISTS event_catalysts (
    ts TIMESTAMPTZ NOT NULL,
    event_id TEXT NOT NULL,
    domain TEXT NOT NULL, -- politico | climatico | macro | regulatorio | sectorial
    region TEXT NOT NULL DEFAULT 'GLOBAL',
    sectors TEXT[] NOT NULL DEFAULT ARRAY[]::TEXT[],
    severity DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    sentiment_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    summary TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'rss',
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    PRIMARY KEY (event_id, ts)
);

SELECT create_hypertable('event_catalysts', 'ts', if_not_exists => TRUE);
CREATE INDEX IF NOT EXISTS idx_event_catalysts_domain_ts
    ON event_catalysts (domain, ts DESC);
CREATE INDEX IF NOT EXISTS idx_event_catalysts_sectors_gin
    ON event_catalysts USING GIN (sectors);

CREATE MATERIALIZED VIEW IF NOT EXISTS cagg_sector_daily
WITH (timescaledb.continuous) AS
SELECT
    time_bucket('1 day', ts) AS bucket,
    sector,
    ticker,
    FIRST(COALESCE(adj_close, close), ts) AS open_px,
    MAX(COALESCE(adj_close, close)) AS high_px,
    MIN(COALESCE(adj_close, close)) AS low_px,
    LAST(COALESCE(adj_close, close), ts) AS close_px,
    SUM(volume) AS total_volume
FROM sector_prices
GROUP BY bucket, sector, ticker
WITH NO DATA;

SELECT add_continuous_aggregate_policy(
    'cagg_sector_daily',
    start_offset => INTERVAL '30 days',
    end_offset => INTERVAL '1 day',
    schedule_interval => INTERVAL '1 day',
    if_not_exists => TRUE
);

CREATE OR REPLACE VIEW v_sector_heatmap AS
WITH ordered AS (
    SELECT
        sector,
        ticker,
        ts,
        COALESCE(adj_close, close) AS px,
        volume,
        LAG(COALESCE(adj_close, close), 1) OVER (PARTITION BY ticker ORDER BY ts) AS px_1d,
        LAG(COALESCE(adj_close, close), 5) OVER (PARTITION BY ticker ORDER BY ts) AS px_5d,
        LAG(COALESCE(adj_close, close), 20) OVER (PARTITION BY ticker ORDER BY ts) AS px_20d,
        AVG(volume) OVER (
            PARTITION BY ticker
            ORDER BY ts
            ROWS BETWEEN 19 PRECEDING AND CURRENT ROW
        ) AS vol_ma20,
        ROW_NUMBER() OVER (PARTITION BY ticker ORDER BY ts DESC) AS rn
    FROM sector_prices
),
latest_px AS (
    SELECT * FROM ordered WHERE rn = 1
),
latest_sent AS (
    SELECT
        sector,
        AVG(score) AS avg_sentiment_7d
    FROM crowd_sentiment
    WHERE ts >= NOW() - INTERVAL '7 days'
    GROUP BY sector
),
recent_events AS (
    SELECT
        s AS sector,
        COUNT(*) AS events_30d,
        AVG(sentiment_score) AS event_sentiment_30d
    FROM event_catalysts ec, UNNEST(ec.sectors) AS s
    WHERE ec.ts >= NOW() - INTERVAL '30 days'
    GROUP BY s
)
SELECT
    lp.sector,
    lp.ticker,
    lp.ts AS as_of_ts,
    lp.px AS last_close,
    CASE WHEN lp.px_1d > 0 THEN (lp.px / lp.px_1d) - 1.0 ELSE NULL END AS ret_1d,
    CASE WHEN lp.px_5d > 0 THEN (lp.px / lp.px_5d) - 1.0 ELSE NULL END AS ret_5d,
    CASE WHEN lp.px_20d > 0 THEN (lp.px / lp.px_20d) - 1.0 ELSE NULL END AS ret_20d,
    CASE WHEN lp.vol_ma20 > 0 THEN lp.volume / lp.vol_ma20 ELSE NULL END AS rel_volume_20d,
    ls.avg_sentiment_7d,
    COALESCE(re.events_30d, 0) AS events_30d,
    re.event_sentiment_30d
FROM latest_px lp
LEFT JOIN latest_sent ls ON ls.sector = lp.sector
LEFT JOIN recent_events re ON re.sector = lp.sector;

CREATE OR REPLACE VIEW v_cross_domain_signals AS
WITH daily_ret AS (
    SELECT
        time_bucket('1 day', ts) AS day,
        sector,
        ticker,
        LAST(COALESCE(adj_close, close), ts) AS close_px
    FROM sector_prices
    GROUP BY day, sector, ticker
),
sent_day AS (
    SELECT
        time_bucket('1 day', ts) AS day,
        sector,
        AVG(score) AS crowd_score
    FROM crowd_sentiment
    GROUP BY day, sector
),
exo_day AS (
    SELECT
        time_bucket('1 day', ts) AS day,
        MAX(CASE WHEN series_id = 'VIXCLS' THEN value END) AS vix,
        MAX(CASE WHEN series_id = 'FEDFUNDS' THEN value END) AS fed_funds,
        MAX(CASE WHEN series_id = 'ONI_ENSO' THEN value END) AS oni_enso,
        MAX(CASE WHEN series_id = 'FX_PEN_USD' THEN value END) AS fx_pen_usd
    FROM exogenous_series
    GROUP BY day
),
ev_day AS (
    SELECT
        time_bucket('1 day', ec.ts) AS day,
        s AS sector,
        COUNT(*) AS event_count,
        ARRAY_AGG(DISTINCT ec.domain) AS domains
    FROM event_catalysts ec, UNNEST(ec.sectors) AS s
    GROUP BY day, s
)
SELECT
    dr.day,
    dr.sector,
    dr.ticker,
    dr.close_px,
    sd.crowd_score,
    ed.vix,
    ed.fed_funds,
    ed.oni_enso,
    ed.fx_pen_usd,
    COALESCE(ev.event_count, 0) AS event_count,
    ev.domains AS event_domains
FROM daily_ret dr
LEFT JOIN sent_day sd ON sd.day = dr.day AND sd.sector = dr.sector
LEFT JOIN exo_day ed ON ed.day = dr.day
LEFT JOIN ev_day ev ON ev.day = dr.day AND ev.sector = dr.sector;
