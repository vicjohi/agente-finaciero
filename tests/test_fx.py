"""Pruebas unitarias e integración offline para fx.py y cierres P0-2, P0-3, P0-4 y P2-1."""

from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from src.agent.orchestrator import answer_question
from src.db.schema import connect_sqlite, init_market_db
from src.engine.decision_gate import BLOQUEADO
from src.engine.fx import (
    FxStaleError,
    FxUnavailableError,
    get_usd_per_pen,
    pen_to_usd,
    prices_in_base,
    usd_to_pen,
)
from src.engine.simulation_lab import create_pen_simulation, evaluate_simulation
from src.jobs.ingest_personal import ingest_csv_files
from src.jobs.run_paper import run_paper_cycle
from src.jobs.sync_market import sync_etf_metadata, upsert_fx_rates, upsert_prices

ROOT_DIR = Path(__file__).resolve().parent.parent
POLICY_YAML = ROOT_DIR / "config" / "politica.yaml"
POLICY_MD = ROOT_DIR / "config" / "politica_inversion.md"
DECISION_YAML = ROOT_DIR / "config" / "decision.yaml"
COMPOSE_YAML = ROOT_DIR / "compose.yaml"


class _DummyEmbedder:
    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3, 0.4] for _ in texts]


class _FakeGeminiModels:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        usage = SimpleNamespace(
            prompt_token_count=20,
            candidates_token_count=10,
            total_token_count=30,
        )
        return SimpleNamespace(text="Respuesta externa", usage_metadata=usage)


class _FakeGeminiClient:
    def __init__(self) -> None:
        self.models = _FakeGeminiModels()


class _FakeOllamaClient:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def chat(self, *, model: str, messages: list[dict[str, str]]) -> dict:
        self.calls.append({"model": model, "messages": messages})
        return {
            "message": {"role": "assistant", "content": "Respuesta local"},
            "prompt_eval_count": 20,
            "eval_count": 10,
        }


@pytest.fixture()
def fx_market_db(tmp_path: Path) -> Path:
    path = tmp_path / "market.db"
    init_market_db(path)
    upsert_fx_rates(
        path,
        [
            {"base_currency": "PEN", "quote_currency": "USD", "date": "2026-12-01", "rate": 0.27},
            {"base_currency": "PEN", "quote_currency": "USD", "date": "2026-12-08", "rate": 0.28},
            {"base_currency": "EUR", "quote_currency": "USD", "date": "2026-12-09", "rate": 1.1},
        ],
    )
    return path


def _seed_personal_and_market(
    tmp_path: Path,
    *,
    with_pen_fx: bool = True,
    fx_date: str = "2026-11-20",
) -> tuple[Path, Path, Path]:
    personal_db = tmp_path / "personal.db"
    market_db = tmp_path / "market.db"
    journal_db = tmp_path / "journal.db"

    init_market_db(market_db)
    sync_etf_metadata(market_db, policy_path=POLICY_YAML)
    upsert_prices(
        market_db,
        [
            {"ticker": "VWRA", "date": "2026-11-18", "close": 100.0, "adj_close": 100.0, "currency": "USD"},
            {"ticker": "VWRA", "date": "2026-11-20", "close": 100.0, "adj_close": 100.0, "currency": "USD"},
            {"ticker": "AGGU", "date": "2026-11-18", "close": 100.0, "adj_close": 100.0, "currency": "USD"},
            {"ticker": "AGGU", "date": "2026-11-20", "close": 100.0, "adj_close": 100.0, "currency": "USD"},
            {"ticker": "IGLN", "date": "2026-11-18", "close": 100.0, "adj_close": 100.0, "currency": "USD"},
            {"ticker": "IGLN", "date": "2026-11-20", "close": 100.0, "adj_close": 100.0, "currency": "USD"},
            {"ticker": "IUIT", "date": "2026-11-18", "close": 100.0, "adj_close": 100.0, "currency": "USD"},
            {"ticker": "IUIT", "date": "2026-11-20", "close": 100.0, "adj_close": 100.0, "currency": "USD"},
        ],
    )
    if with_pen_fx:
        upsert_fx_rates(
            market_db,
            [
                {"base_currency": "PEN", "quote_currency": "USD", "date": fx_date, "rate": 0.27},
                {"base_currency": "EUR", "quote_currency": "USD", "date": "2026-11-20", "rate": 1.08},
            ],
        )

    tx_csv = tmp_path / "tx.csv"
    tx_csv.write_text(
        "date,account_id,account_name,account_type,is_liquid,tx_type,category,ticker,quantity,price,amount,fee,currency,description\n"
        "2026-10-01,bank_pen,Banco PEN,checking,1,deposit,reserva,,0,0,12345.67,0,PEN,Colchon\n"
        "2026-10-15,bank_pen,Banco PEN,checking,1,expense,vivienda,,0,0,1000,0,PEN,Gasto oct\n"
        "2026-11-15,bank_pen,Banco PEN,checking,1,expense,vivienda,,0,0,1000,0,PEN,Gasto nov\n"
        "2026-11-20,ibkr_usd,IBKR,brokerage,0,buy,nucleo,VWRA,6.3,100,630,0,USD,VWRA\n"
        "2026-11-20,ibkr_usd,IBKR,brokerage,0,buy,nucleo,AGGU,1.8,100,180,0,USD,AGGU\n"
        "2026-11-20,ibkr_usd,IBKR,brokerage,0,buy,satelites,IGLN,0.6,100,60,0,USD,IGLN\n"
        "2026-11-20,ibkr_usd,IBKR,brokerage,0,buy,satelites,IUIT,0.6,100,60,0,USD,IUIT\n",
        encoding="utf-8",
    )
    ingest_csv_files(
        [tx_csv],
        db_path=personal_db,
        policy_path=POLICY_YAML,
        market_db=market_db if with_pen_fx else None,
    )
    return personal_db, market_db, journal_db


def test_uses_latest_on_or_before(fx_market_db: Path) -> None:
    rate, d = get_usd_per_pen(fx_market_db, "2026-12-09")
    assert rate == 0.28 and d == date(2026, 12, 8)
    with connect_sqlite(fx_market_db, read_only=True) as conn:
        mode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
    assert mode == "delete"


def test_no_lookahead(fx_market_db: Path) -> None:
    with pytest.raises(FxUnavailableError):
        get_usd_per_pen(fx_market_db, "2026-11-30")


def test_stale_fails_closed_even_if_other_pairs_fresh(fx_market_db: Path) -> None:
    with pytest.raises(FxStaleError):
        get_usd_per_pen(fx_market_db, "2026-12-20")


def test_inverse_pair_and_date_priority(tmp_path: Path) -> None:
    p = tmp_path / "m.db"
    init_market_db(p)
    upsert_fx_rates(
        p,
        [
            {"base_currency": "PEN", "quote_currency": "USD", "date": "2026-12-05", "rate": 0.27},
            {"base_currency": "USD", "quote_currency": "PEN", "date": "2026-12-09", "rate": 4.0},
        ],
    )
    rate, d = get_usd_per_pen(p, datetime(2026, 12, 9, 18, 30))
    assert d == date(2026, 12, 9)
    assert abs(rate - 0.25) < 1e-12


def test_quantity_acceptance_case_and_edge_validations() -> None:
    px_pen = prices_in_base({"vwra": 100.0, "local_etf": 50.0}, 0.27, ticker_currencies={"LOCAL_ETF": "PEN"})
    assert abs(1000.0 / px_pen["VWRA"] - 2.7) < 1e-5
    assert px_pen["LOCAL_ETF"] == 50.0

    for bad_fx in (0.0, -0.27, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            usd_to_pen(100.0, bad_fx)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            pen_to_usd(100.0, bad_fx)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            prices_in_base({"VWRA": 100.0}, bad_fx)  # type: ignore[arg-type]

    for bad_px in (0.0, -10.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            prices_in_base({"VWRA": bad_px}, 0.27)


def test_p0_2_run_paper_and_orchestrator_fail_closed_without_fx(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRADING_MODE", "paper")
    personal_db, market_db, journal_db = _seed_personal_and_market(tmp_path, with_pen_fx=False)

    with pytest.raises(FxUnavailableError):
        run_paper_cycle(
            personal_db=personal_db,
            market_db=market_db,
            journal_db=journal_db,
            policy_path=POLICY_YAML,
            contribution_base=1000.0,
            target_weights={"VWRA": 0.75, "AGGU": 0.15, "IGLN": 0.05, "IUIT": 0.05},
            dry_run=True,
            as_of=date(2026, 11, 20),
            decision_config_path=DECISION_YAML,
        )

    fake_ollama = _FakeOllamaClient()
    resp = answer_question(
        "¿Cuánto debo comprar hoy?",
        personal_db=personal_db,
        market_db=market_db,
        journal_db=journal_db,
        lancedb_path=tmp_path / "lancedb",
        policy_path=POLICY_YAML,
        policy_md_path=POLICY_MD,
        contribution_base=1000.0,
        target_weights={"VWRA": 0.75, "AGGU": 0.15, "IGLN": 0.05, "IUIT": 0.05},
        embedder=_DummyEmbedder(),
        llm_client=fake_ollama,
        as_of=date(2026, 11, 20),
        decision_config_path=DECISION_YAML,
    )
    assert resp.decision_gate is not None
    assert resp.decision_gate.status == BLOQUEADO
    assert resp.proposal_hash is None


def test_p2_1_simulation_lab_no_lookahead_and_fails_on_stale_fx(tmp_path: Path) -> None:
    _, market_db, journal_db = _seed_personal_and_market(
        tmp_path, with_pen_fx=True, fx_date="2026-11-20"
    )
    # Fecha anterior a la primera observación FX (2026-11-20): no debe mirar al futuro.
    with pytest.raises(FxUnavailableError):
        create_pen_simulation(
            capital_pen=1000.0,
            start_date="2026-11-18",
            market_db=market_db,
            journal_db=journal_db,
            policy_path=POLICY_YAML,
            target_weights={"VWRA": 0.80, "AGGU": 0.20},
        )

    sim = create_pen_simulation(
        capital_pen=1000.0,
        start_date="2026-11-20",
        market_db=market_db,
        journal_db=journal_db,
        policy_path=POLICY_YAML,
        target_weights={"VWRA": 0.80, "AGGU": 0.20},
    )
    with pytest.raises(FxStaleError):
        evaluate_simulation(
            sim.id,
            end_date="2026-12-05",
            market_db=market_db,
            journal_db=journal_db,
            lancedb_path=tmp_path / "lancedb",
            policy_path=POLICY_YAML,
            policy_md_path=POLICY_MD,
            embedder=_DummyEmbedder(),
            llm_client=_FakeOllamaClient(),
        )


def test_p0_3_compose_isolates_credentials_and_removes_default_password() -> None:
    if not COMPOSE_YAML.is_file():
        return
    raw_text = COMPOSE_YAML.read_text(encoding="utf-8")
    assert "changeme_local_only" not in raw_text

    cfg = yaml.safe_load(raw_text)
    services = cfg["services"]
    assert "env_file" not in services["test"]

    def _paths(svc_name: str) -> list[str]:
        entries = services[svc_name].get("env_file") or []
        return [e["path"] if isinstance(e, dict) else str(e) for e in entries]

    assert ".env.llm" in _paths("agent")
    assert ".env.broker" not in _paths("agent")
    assert ".env.broker" in _paths("executor")
    assert ".env.llm" not in _paths("executor")
    assert ".env.broker" in _paths("ib-gateway")
    ib_env = services["ib-gateway"].get("environment") or {}
    assert "TWS_USERID" not in ib_env
    assert "TWS_PASSWORD" not in ib_env
    assert ib_env.get("TRADING_MODE") == "paper"
    for svc in ("ingest", "simulator", "sync", "convert", "backup", "analytics-sync"):
        assert ".env.llm" not in _paths(svc)
        assert ".env.broker" not in _paths(svc)


def test_p0_4_orchestrator_redacts_personal_amounts_for_external_llm(tmp_path: Path) -> None:
    personal_db, market_db, journal_db = _seed_personal_and_market(tmp_path, with_pen_fx=True)
    lancedb_dir = tmp_path / "lancedb"
    gemini_client = _FakeGeminiClient()
    ollama_client = _FakeOllamaClient()

    answer_question(
        "Analiza mi cartera",
        personal_db=personal_db,
        market_db=market_db,
        journal_db=journal_db,
        lancedb_path=lancedb_dir,
        policy_path=POLICY_YAML,
        policy_md_path=POLICY_MD,
        contribution_base=1000.0,
        target_weights={"VWRA": 0.75, "AGGU": 0.15, "IGLN": 0.05, "IUIT": 0.05},
        embedder=_DummyEmbedder(),
        llm_client=gemini_client,
        as_of=date(2026, 11, 20),
        decision_config_path=DECISION_YAML,
    )
    assert len(gemini_client.models.calls) == 1
    ext_prompt = gemini_client.models.calls[0]["contents"]
    assert "external_redacted" in ext_prompt
    for forbidden in (
        "patrimonio_total_base",
        "valor_mercado_base",
        "liquidez_total_base",
        "amount_base",
        "10345.67",
    ):
        assert forbidden not in ext_prompt
    for allowed in ("peso_portafolio_invertido", "meses_liquidez", "decision_gate"):
        assert allowed in ext_prompt

    answer_question(
        "Analiza mi cartera",
        personal_db=personal_db,
        market_db=market_db,
        journal_db=journal_db,
        lancedb_path=lancedb_dir,
        policy_path=POLICY_YAML,
        policy_md_path=POLICY_MD,
        contribution_base=1000.0,
        target_weights={"VWRA": 0.75, "AGGU": 0.15, "IGLN": 0.05, "IUIT": 0.05},
        embedder=_DummyEmbedder(),
        llm_client=ollama_client,
        as_of=date(2026, 11, 20),
        decision_config_path=DECISION_YAML,
    )
    assert len(ollama_client.calls) == 1
    local_prompt = ollama_client.calls[0]["messages"][1]["content"]
    assert "patrimonio_total_base" in local_prompt
    assert "valor_mercado_base" in local_prompt
    assert "amount_base" in local_prompt
    assert "10345.67" in local_prompt
