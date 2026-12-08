"""Pruebas unitarias offline para TimescaleDB, mapas de calor, rubros y gobernanza."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml

from src.db.timescale import (
    build_ticker_sector_map,
    build_timescale_dsn,
    compute_sector_heatmap_dataframe,
    ensure_timescale_schema,
    load_init_sql,
    load_sector_catalog,
    sync_market_sqlite_to_timescale,
    upsert_crowd_sentiment,
    upsert_event_catalysts,
)
from src.jobs.sync_market import sync_etf_metadata, upsert_fx_rates, upsert_prices
from src.jobs.sync_timescale import main as sync_timescale_main

ROOT_DIR = Path(__file__).resolve().parent.parent
FIXTURES_DIR = ROOT_DIR / "tests" / "fixtures"
POLICY_YAML = ROOT_DIR / "config" / "politica.yaml"
RUBROS_YAML = ROOT_DIR / "config" / "rubros.yaml"
GOVERNANCE_YAML = ROOT_DIR / "config" / "governance_evolucion.yaml"
INIT_SQL = ROOT_DIR / "sql" / "timescaledb" / "init.sql"
PRICES_CSV = FIXTURES_DIR / "sample_market_prices.csv"


class _FakePgCursor:
    def __init__(self, log: list[dict[str, Any]]) -> None:
        self._log = log

    def execute(self, sql: str, params: Any = None) -> None:
        self._log.append({"op": "execute", "sql": sql, "params": params})

    def executemany(self, sql: str, seq_of_params: list[tuple[Any, ...]]) -> None:
        self._log.append({"op": "executemany", "sql": sql, "rows": list(seq_of_params)})

    def __enter__(self) -> _FakePgCursor:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


class _FakePgConn:
    def __init__(self) -> None:
        self.ops: list[dict[str, Any]] = []
        self.commits = 0

    def cursor(self) -> _FakePgCursor:
        return _FakePgCursor(self.ops)

    def commit(self) -> None:
        self.commits += 1


def _seed_market_db(market_db: Path) -> None:
    sync_etf_metadata(market_db, policy_path=POLICY_YAML)
    with PRICES_CSV.open("r", encoding="utf-8", newline="") as fh:
        upsert_prices(market_db, list(csv.DictReader(fh)))
    upsert_fx_rates(
        market_db,
        [
            {"base_currency": "PEN", "quote_currency": "USD", "date": "2026-09-01", "rate": 0.2700},
            {"base_currency": "PEN", "quote_currency": "USD", "date": "2026-10-12", "rate": 0.2600},
        ],
    )


def test_timescaledb_init_sql_define_hypertables_y_vistas() -> None:
    sql_text = load_init_sql(INIT_SQL)
    assert "CREATE EXTENSION IF NOT EXISTS timescaledb;" in sql_text
    for table_name in (
        "sector_prices",
        "exogenous_series",
        "crowd_sentiment",
        "event_catalysts",
    ):
        assert f"CREATE TABLE IF NOT EXISTS {table_name}" in sql_text
        assert f"create_hypertable('{table_name}', 'ts', if_not_exists => TRUE)" in sql_text

    assert "CREATE MATERIALIZED VIEW IF NOT EXISTS cagg_sector_daily" in sql_text
    assert "CREATE OR REPLACE VIEW v_sector_heatmap" in sql_text
    assert "CREATE OR REPLACE VIEW v_cross_domain_signals" in sql_text


def test_rubros_y_governance_configs_son_validos() -> None:
    catalog = load_sector_catalog(RUBROS_YAML)
    assert catalog["schema_version"] >= 1
    rubros = catalog["rubros"]
    for expected in (
        "renta_variable_global",
        "renta_fija_liquidez",
        "tecnologia",
        "mineria_metales",
        "energia",
        "agro_alimentos",
    ):
        assert expected in rubros
        assert "etfs_investigacion" in rubros[expected]
        assert "drivers_causales" in rubros[expected]

    ticker_map = build_ticker_sector_map(RUBROS_YAML)
    assert ticker_map["VWRA"] == "renta_variable_global"
    assert ticker_map["IUIT"] == "tecnologia"
    assert ticker_map["IGLN"] == "mineria_metales"

    gov = yaml.safe_load(GOVERNANCE_YAML.read_text(encoding="utf-8"))
    niveles = gov["niveles"]
    assert set(niveles.keys()) == {
        "nivel_1_autonomo",
        "nivel_2_propuesta_validada",
        "nivel_3_confirmacion_humana",
    }
    assert "config/rubros.yaml" in niveles["nivel_2_propuesta_validada"]["artefactos"]
    assert (
        ".agents/skills/timescaledb-analytics-architect/SKILL.md"
        in niveles["nivel_2_propuesta_validada"]["artefactos"]
    )
    assert (
        ".agents/skills/decision-protocol/SKILL.md"
        in niveles["nivel_3_confirmacion_humana"]["artefactos"]
    )
    assert (
        "config/decision.yaml"
        in niveles["nivel_3_confirmacion_humana"]["artefactos"]
    )


def test_sync_market_sqlite_to_timescale_idempotente_y_ro(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    market_db = tmp_path / "market.db"
    _seed_market_db(market_db)

    monkeypatch.delenv("TIMESCALE_DSN", raising=False)
    dsn = build_timescale_dsn(
        host="timescaledb",
        port=5432,
        dbname="fin_analytics",
        user="fin_agent",
        password="secret",
    )
    assert dsn == "postgresql://fin_agent:secret@timescaledb:5432/fin_analytics"

    fake_conn = _FakePgConn()
    ensure_timescale_schema(sql_path=INIT_SQL, conn=fake_conn)
    assert fake_conn.commits == 1

    stats = sync_market_sqlite_to_timescale(
        market_db,
        rubros_path=RUBROS_YAML,
        conn=fake_conn,
    )
    assert stats["prices_synced"] > 0
    assert stats["exogenous_synced"] == 2
    assert not Path(f"{market_db}-wal").exists()
    assert not Path(f"{market_db}-shm").exists()

    price_ops = [op for op in fake_conn.ops if op["op"] == "executemany" and "sector_prices" in op["sql"]]
    exo_ops = [op for op in fake_conn.ops if op["op"] == "executemany" and "exogenous_series" in op["sql"]]
    assert len(price_ops) == 1
    assert "ON CONFLICT (ticker, ts) DO UPDATE" in price_ops[0]["sql"]
    assert any(row[1] == "VWRA" and row[2] == "renta_variable_global" for row in price_ops[0]["rows"])
    assert len(exo_ops) == 1
    assert any(row[1] == "FX_PEN_USD" and row[2] == "fx" for row in exo_ops[0]["rows"])

    sent_count = upsert_crowd_sentiment(
        [
            {
                "ts": "2026-10-12",
                "sector": "mineria_metales",
                "ticker": "COPX",
                "metric_name": "flow_zscore",
                "score": 0.45,
                "raw_value": 1.8,
                "sample_size": 120,
                "source": "cot",
            }
        ],
        conn=fake_conn,
    )
    assert sent_count == 1

    ev_count = upsert_event_catalysts(
        [
            {
                "ts": "2026-10-12",
                "event_id": "ev-enso-001",
                "domain": "climatico",
                "region": "LATAM",
                "sectors": ["agro_alimentos", "mineria_metales"],
                "severity": 0.8,
                "sentiment_score": -0.4,
                "summary": "Alerta El Niño moderado en costa del Pacífico.",
                "source": "noaa",
                "metadata": {"oni": 1.2},
            }
        ],
        conn=fake_conn,
    )
    assert ev_count == 1
    ev_op = [op for op in fake_conn.ops if op["op"] == "executemany" and "event_catalysts" in op["sql"]][0]
    assert json.loads(ev_op["rows"][0][9]) == {"oni": 1.2}

    rc = sync_timescale_main(
        [
            "--market-db",
            str(market_db),
            "--rubros",
            str(RUBROS_YAML),
            "--dry-run",
        ]
    )
    assert rc == 0


def test_compute_sector_heatmap_dataframe_determinista() -> None:
    dates = pd.date_range("2026-09-01", periods=25, freq="D")
    rows = []
    for i, d in enumerate(dates):
        rows.append(
            {
                "date": d.strftime("%Y-%m-%d"),
                "ticker": "VWRA",
                "close": 100.0 + i,
                "adj_close": 100.0 + i,
                "volume": 1000.0 if i < 24 else 2000.0,
            }
        )
        rows.append(
            {
                "date": d.strftime("%Y-%m-%d"),
                "ticker": "IGLN",
                "close": 50.0,
                "adj_close": 50.0,
                "volume": 500.0,
            }
        )
    prices_df = pd.DataFrame(rows)
    sentiment_df = pd.DataFrame(
        [
            {"sector": "renta_variable_global", "score": 0.35},
            {"sector": "mineria_metales", "score": -0.15},
        ]
    )
    events_df = pd.DataFrame(
        [
            {"sector": "mineria_metales"},
            {"sector": "mineria_metales"},
        ]
    )

    heatmap = compute_sector_heatmap_dataframe(
        prices_df,
        sentiment_df=sentiment_df,
        events_df=events_df,
        ticker_to_sector={"VWRA": "renta_variable_global", "IGLN": "mineria_metales"},
    )
    assert list(heatmap["ticker"]) == ["IGLN", "VWRA"]
    vwra_row = heatmap.loc[heatmap["ticker"] == "VWRA"].iloc[0]
    assert vwra_row["sector"] == "renta_variable_global"
    assert vwra_row["last_close"] == pytest.approx(124.0)
    assert vwra_row["ret_1d"] == pytest.approx((124.0 / 123.0) - 1.0, abs=1e-5)
    assert vwra_row["ret_5d"] == pytest.approx((124.0 / 119.0) - 1.0, abs=1e-5)
    assert vwra_row["ret_20d"] == pytest.approx((124.0 / 104.0) - 1.0, abs=1e-5)
    assert vwra_row["rel_volume_20d"] > 1.8
    assert vwra_row["sentiment_score"] == pytest.approx(0.35)
    assert vwra_row["events_30d"] == 0

    igln_row = heatmap.loc[heatmap["ticker"] == "IGLN"].iloc[0]
    assert igln_row["events_30d"] == 2
    assert igln_row["sentiment_score"] == pytest.approx(-0.15)


def test_skills_frontmatter_valido_si_presentes() -> None:
    skills_dir = ROOT_DIR / ".agents" / "skills"
    if not skills_dir.is_dir():
        pytest.skip(".agents/ excluido del contexto Docker (.dockerignore)")

    skill_files = sorted(skills_dir.glob("*/SKILL.md"))
    assert len(skill_files) >= 8
    for skill_md in skill_files:
        content = skill_md.read_text(encoding="utf-8")
        assert content.startswith("---\n"), f"Falta frontmatter en {skill_md}"
        parts = content.split("---\n", 2)
        assert len(parts) >= 3, f"Frontmatter incompleto en {skill_md}"
        meta = yaml.safe_load(parts[1])
        assert isinstance(meta, dict)
        assert meta.get("name") == skill_md.parent.name
        assert isinstance(meta.get("description"), str) and len(meta["description"].strip()) > 10
