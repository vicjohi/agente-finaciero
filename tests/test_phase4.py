"""Pruebas unitarias offline para Fase 4 (sin llamadas reales a internet ni Gemini)."""

from __future__ import annotations

import csv
import hashlib
import math
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.agent import llm
from src.agent.orchestrator import answer_question
from src.db.journal import (
    get_recent_alerts,
    get_recent_decisions,
    get_recent_queries,
    init_journal_db,
    log_decision,
    log_validator_alerts,
)
from src.db.rag import index_documents
from src.db.schema import connect_sqlite
from src.engine.optimizer import (
    compute_portfolio_metrics_from_db,
    compute_rebalance_plan,
)
from src.engine.simulator import simulate_from_market_db, simulate_portfolio
from src.engine.validator import PolicyAlert
from src.jobs.ask_agent import main as ask_agent_main
from src.jobs.ingest_personal import ingest_csv_files, upsert_fx_reference
from src.jobs.sync_market import sync_etf_metadata, upsert_prices

ROOT_DIR = Path(__file__).resolve().parent.parent
FIXTURES_DIR = ROOT_DIR / "tests" / "fixtures"
POLICY_YAML = ROOT_DIR / "config" / "politica.yaml"
POLICY_MD = ROOT_DIR / "config" / "politica_inversion.md"
PRICES_CSV = FIXTURES_DIR / "sample_market_prices.csv"
TRANSACTIONS_CSV = FIXTURES_DIR / "sample_transactions.csv"


class _DeterministicHashEmbedder:
    """Embedder determinista sin red ni torch para pruebas RAG."""

    def __init__(self, dims: int = 32) -> None:
        self.dims = dims

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dims
            for tok in re.findall(r"[a-z0-9áéíóúñ]+", text.lower()):
                digest = hashlib.sha256(tok.encode("utf-8")).digest()
                idx = int.from_bytes(digest[:2], "big") % self.dims
                vec[idx] += 1.0 if digest[2] % 2 == 0 else -1.0
            norm = math.sqrt(sum(v * v for v in vec))
            vectors.append([v / norm for v in vec] if norm > 0 else [1.0] + [0.0] * (self.dims - 1))
        return vectors


def _seed_market_db_from_csv(market_db: Path) -> None:
    sync_etf_metadata(market_db, policy_path=POLICY_YAML)
    with PRICES_CSV.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    upsert_prices(market_db, rows)


def test_optimizer_rebalanceo_banda_liquidez_y_costos() -> None:
    # 1. Dentro de banda (nucleo 90%, satelites 10%) y sin aporte nuevo -> no requiere rebalanceo.
    no_reb = compute_rebalance_plan(
        positions_base={"VWRA": 6900.0, "AGGU": 2100.0, "IUIT": 500.0, "IGLN": 500.0},
        target_weights={"VWRA": 0.70, "AGGU": 0.20, "IUIT": 0.05, "IGLN": 0.05},
        contribution_base=0.0,
        liquidity_base=7000.0,
        monthly_expense_base=1000.0,
        policy_path=POLICY_YAML,
    )
    assert no_reb.needs_rebalance is False
    assert no_reb.orders == []
    assert no_reb.validation.approved is True

    # 2. Déficit de liquidez (< 6 meses): el aporte repone liquidez primero.
    liq_first = compute_rebalance_plan(
        positions_base={"VWRA": 7000.0, "AGGU": 2000.0, "IUIT": 500.0, "IGLN": 500.0},
        target_weights={"VWRA": 0.70, "AGGU": 0.20, "IUIT": 0.05, "IGLN": 0.05},
        contribution_base=1500.0,
        liquidity_base=5000.0,  # faltan 1000 USD para 6 meses * 1000
        monthly_expense_base=1000.0,
        policy_path=POLICY_YAML,
    )
    assert liq_first.liquidity_reserved_base == pytest.approx(1000.0)
    assert liq_first.investable_contribution_base == pytest.approx(500.0)
    assert sum(o.amount_base for o in liq_first.orders) == pytest.approx(500.0)
    assert liq_first.validation.approved is True

    # 3. Ruptura de banda (> 5%) con aporte insuficiente -> compras y ventas deterministas.
    rebal = compute_rebalance_plan(
        positions_base={"VWRA": 8000.0, "AGGU": 1000.0, "IUIT": 500.0, "IGLN": 500.0},
        target_weights={"VWRA": 0.70, "AGGU": 0.20, "IUIT": 0.05, "IGLN": 0.05},
        contribution_base=200.0,
        liquidity_base=7000.0,
        monthly_expense_base=1000.0,
        fee_pct=0.001,
        allow_sells=True,
        policy_path=POLICY_YAML,
    )
    assert rebal.needs_rebalance is True
    by_ticker = {o.ticker: o for o in rebal.orders}
    assert by_ticker["VWRA"].action == "SELL"
    assert by_ticker["AGGU"].action == "BUY"
    assert rebal.post_weights["VWRA"] == pytest.approx(0.70, abs=1e-4)
    assert rebal.post_weights["AGGU"] == pytest.approx(0.20, abs=1e-4)
    assert rebal.total_estimated_cost_base > 0
    assert rebal.validation.approved is True

    # 4. Comisión superior a costo_operacion_max_pct (0.005) -> rechazada por validador.
    expensive = compute_rebalance_plan(
        positions_base={"VWRA": 7000.0, "AGGU": 2000.0, "IUIT": 500.0, "IGLN": 500.0},
        target_weights={"VWRA": 0.70, "AGGU": 0.20, "IUIT": 0.05, "IGLN": 0.05},
        contribution_base=1000.0,
        liquidity_base=7000.0,
        monthly_expense_base=1000.0,
        fee_pct=0.01,
        policy_path=POLICY_YAML,
    )
    assert expensive.validation.approved is False
    assert any(a.code == "TRADE_COST_EXCEEDED" for a in expensive.validation.alerts)
    assert all(not o.within_cost_limit for o in expensive.orders)


def test_optimizer_metricas_pyportfolioopt_desde_market_db_ro(tmp_path: Path) -> None:
    market_db = tmp_path / "market.db"
    _seed_market_db_from_csv(market_db)

    metrics = compute_portfolio_metrics_from_db(
        market_db,
        weights={"VWRA": 0.75, "AGGU": 0.20, "IUIT": 0.05},
    )
    assert metrics.n_observations == 30
    assert set(metrics.tickers) == {"VWRA", "AGGU", "IUIT"}
    assert metrics.annual_volatility > 0
    assert math.isfinite(metrics.expected_annual_return)
    assert math.isfinite(metrics.sharpe_ratio)
    assert sum(metrics.min_volatility_weights.values()) == pytest.approx(1.0, abs=1e-3)


def test_simulator_vectorbt_sin_lookahead_bias() -> None:
    dates = pd.date_range("2026-01-01", periods=10, freq="D")
    # Salto +50% exactamente en t=5 (de 100 a 150).
    vwra_prices = [100.0, 100.0, 100.0, 100.0, 100.0, 150.0, 150.0, 150.0, 150.0, 150.0]
    prices = pd.DataFrame({"VWRA": vwra_prices, "AGGU": [100.0] * 10}, index=dates)

    # La señal de compra en VWRA se genera al cierre de t=5 -> debe ejecutarse en t=6 (precio 150).
    signals = pd.DataFrame(np.nan, index=dates, columns=["VWRA", "AGGU"], dtype=float)
    signals.iloc[0] = [0.0, 1.0]
    signals.iloc[5] = [1.0, 0.0]

    res = simulate_portfolio(
        prices,
        signals,
        initial_cash=10_000.0,
        fees=0.0,
        slippage=0.0,
        benchmark_weights=None,
    )
    # Al ejecutarse en t=6 a 150 y permanecer plano en 150 hasta t=9, el retorno debe ser ~0%.
    assert res.orders_count >= 2
    assert res.total_return == pytest.approx(0.0, abs=1e-6)
    assert res.final_value == pytest.approx(10_000.0, abs=1e-4)


def test_simulator_vectorbt_con_fees_slippage_y_benchmark(tmp_path: Path) -> None:
    market_db = tmp_path / "market.db"
    _seed_market_db_from_csv(market_db)

    targets = {"VWRA": 0.70, "AGGU": 0.25, "IUIT": 0.05}
    res_no_cost = simulate_from_market_db(
        market_db,
        target_weights=targets,
        initial_cash=10_000.0,
        fees=0.0,
        slippage=0.0,
        policy_path=POLICY_YAML,
        rebalance_freq="M",
    )
    res_with_cost = simulate_from_market_db(
        market_db,
        target_weights=targets,
        initial_cash=10_000.0,
        fees=0.002,
        slippage=0.001,
        policy_path=POLICY_YAML,
        rebalance_freq="M",
    )

    assert res_with_cost.n_periods == 30
    assert res_with_cost.orders_count > 0
    assert res_with_cost.total_fees_paid > 0.0
    assert res_with_cost.final_value < res_no_cost.final_value
    assert res_with_cost.max_drawdown <= 0.0
    assert res_with_cost.benchmark_return is not None
    assert res_with_cost.excess_return == pytest.approx(
        res_with_cost.total_return - res_with_cost.benchmark_return,
        abs=1e-5,
    )


def test_journal_db_decisiones_alertas_consultas_y_llm_usage_intacta(tmp_path: Path) -> None:
    journal_db = tmp_path / "journal.db"

    # Registrar primero uso en llm_usage para comprobar que init_journal_db no la altera.
    llm.record_token_usage(
        db_path=journal_db,
        model="gemini-test",
        prompt_tokens=80,
        completion_tokens=20,
        purpose="pre_check",
        timestamp=datetime(2026, 12, 5, 10, 0, tzinfo=timezone.utc),
    )

    init_journal_db(journal_db)
    dec_id = log_decision(
        journal_db,
        action="BUY",
        ticker="VWRA",
        rationale="Aporte mensual al bloque núcleo",
        status="proposed",
        metrics={"amount_base": 1000.0},
    )
    alerts_count = log_validator_alerts(
        journal_db,
        [
            PolicyAlert(
                code="LIQUIDITY_BELOW_MIN",
                severity="ERROR",
                rule="liquidez_meses_gasto",
                message="Liquidez menor a 6 meses",
                actual=4.5,
                limit=6.0,
            )
        ],
        decision_id=dec_id,
    )
    assert alerts_count == 1

    decisions = get_recent_decisions(journal_db)
    alerts = get_recent_alerts(journal_db)
    assert len(decisions) == 1
    assert decisions[0]["ticker"] == "VWRA"
    assert decisions[0]["metrics"] == {"amount_base": 1000.0}
    assert len(alerts) == 1
    assert alerts[0]["code"] == "LIQUIDITY_BELOW_MIN"
    assert llm.get_monthly_token_usage(journal_db, year_month="2026-12") == 100

    conn = sqlite3.connect(str(journal_db))
    try:
        mode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
    finally:
        conn.close()
    assert mode == "delete"


def test_orchestrator_y_cli_ask_agent_con_mock_llm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    personal_db = tmp_path / "personal.db"
    market_db = tmp_path / "market.db"
    journal_db = tmp_path / "journal.db"
    lancedb_dir = tmp_path / "lancedb"
    embedder = _DeterministicHashEmbedder()

    ingest_csv_files([TRANSACTIONS_CSV], db_path=personal_db, policy_path=POLICY_YAML)
    upsert_fx_reference(
        personal_db,
        [{"currency": "PEN", "rate_to_base": 0.27, "as_of_date": "2026-11-30"}],
        moneda_base="USD",
    )
    _seed_market_db_from_csv(market_db)
    index_documents(
        [POLICY_MD, FIXTURES_DIR / "sample_factsheet.md"],
        lancedb_path=lancedb_dir,
        embedder=embedder,
    )

    # Confirmar compatibilidad :ro antes de consultar.
    with connect_sqlite(personal_db, read_only=True) as conn:
        assert conn.execute("SELECT COUNT(*) FROM v_posiciones").fetchone()[0] >= 4

    captured_calls: list[dict] = []

    def fake_ask(prompt: str, **kwargs) -> str:
        captured_calls.append({"prompt": prompt, **kwargs})
        return "Tu portafolio cumple la política: liquidez sobre 6 meses y núcleo en 86%."

    monkeypatch.setattr(llm, "ask", fake_ask)

    resp = answer_question(
        "¿Puedo invertir un aporte de 1000 USD en VWRA y AGGU?",
        personal_db=personal_db,
        market_db=market_db,
        journal_db=journal_db,
        lancedb_path=lancedb_dir,
        policy_path=POLICY_YAML,
        policy_md_path=POLICY_MD,
        contribution_base=1000.0,
        target_weights={"VWRA": 0.66, "AGGU": 0.20, "IUIT": 0.045, "DTLA": 0.045, "IGLN": 0.05},
        embedder=embedder,
        record_journal=True,
    )

    assert len(captured_calls) == 1
    assert "Política de Inversión Personal" in captured_calls[0]["system_prompt"]
    assert "DETERMINISTIC_STATE" in captured_calls[0]["prompt"]
    assert "<fuente_referencia" in captured_calls[0]["prompt"]
    assert resp.validation is not None and resp.validation.approved is True
    assert resp.rebalance_plan is not None
    assert resp.rebalance_plan.investable_contribution_base == pytest.approx(1000.0)
    assert resp.portfolio_metrics is not None
    assert resp.query_id is not None

    queries = get_recent_queries(journal_db)
    assert len(queries) == 1
    assert "¿Puedo invertir un aporte" in queries[0]["question"]

    # Verificar CLI ask_agent con argumentos explícitos.
    exit_code = ask_agent_main(
        [
            "Resume estado del portafolio",
            "--contribution",
            "500",
            "--personal-db",
            str(personal_db),
            "--market-db",
            str(market_db),
            "--journal-db",
            str(journal_db),
            "--lancedb-path",
            str(lancedb_dir),
            "--policy",
            str(POLICY_YAML),
            "--policy-md",
            str(POLICY_MD),
        ]
    )
    assert exit_code == 0
    assert len(captured_calls) == 2
