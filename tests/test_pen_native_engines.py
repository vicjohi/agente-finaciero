"""Pruebas 100% offline de motores nativos en PEN (Bloque 5)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.db.journal import init_journal_db
from src.db.rag import TextEmbedder
from src.db.schema import init_market_db, init_personal_db
from src.engine.optimizer import compute_rebalance_plan
from src.engine.simulation_lab import (
    create_pen_simulation,
    evaluate_simulation,
    run_strategy_tournament_from_db,
)
from src.engine.simulator import simulate_from_market_db, to_base_prices
from src.engine.validator import load_policy, validate_from_personal_db


class _FakeEmbedder(TextEmbedder):
    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3, 0.4] for _ in texts]


class _FakeUsage:
    prompt_token_count = 10
    candidates_token_count = 15
    total_token_count = 25


class _FakeResponse:
    text = "Análisis post-mortem sintético determinista."
    usage_metadata = _FakeUsage()


class _FakeModels:
    def generate_content(self, **kwargs) -> _FakeResponse:
        return _FakeResponse()


class _FakeLLMClient:
    models = _FakeModels()


def _seed_market_db(db_path: Path, *, n_days: int = 220, fx_end: float = 0.27) -> Path:
    init_market_db(db_path)
    dates = pd.bdate_range("2025-01-01", periods=n_days)
    tickers = ["VWRA", "AGGU", "IB01", "IGLN", "IUIT", "DTLA"]

    # Tendencia lineal determinista en USD; PEN se deprecia de 0.30 -> fx_end.
    fx_vals = np.linspace(0.30, fx_end, n_days)

    with sqlite3.connect(db_path) as conn:
        for t_idx, ticker in enumerate(tickers):
            base = 100.0 + t_idx * 5.0
            step = 0.0008 + t_idx * 0.0002
            for i, dt in enumerate(dates):
                px = base * ((1.0 + step) ** i)
                conn.execute(
                    """
                    INSERT INTO prices_daily (ticker, date, open, high, low, close, adj_close, volume, currency, source)
                    VALUES (?, ?, ?, ?, ?, ?, ?, 1000, 'USD', 'test')
                    """,
                    (ticker, dt.strftime("%Y-%m-%d"), px, px, px, px, px),
                )
        for i, dt in enumerate(dates):
            conn.execute(
                """
                INSERT INTO fx_rates (base_currency, quote_currency, date, rate, source)
                VALUES ('PEN', 'USD', ?, ?, 'test')
                """,
                (dt.strftime("%Y-%m-%d"), float(fx_vals[i])),
            )
            conn.execute(
                """
                INSERT INTO exogenous_series (series_id, date, domain, value, unit, source)
                VALUES ('VIXCLS', ?, 'macro', ?, 'pts', 'test')
                """,
                (dt.strftime("%Y-%m-%d"), 16.0 + (i % 5)),
            )
        conn.commit()
    return db_path


def test_to_base_prices_ffill_without_bfill() -> None:
    dates = pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"])
    prices_usd = pd.DataFrame({"VWRA": [100.0, 102.0, 104.0, 106.0]}, index=dates)
    # FX comienza recién el 2026-01-02 y omite 2026-01-03 -> sin bfill, 2026-01-01 debe quedar fuera.
    fx_pen_usd = pd.Series(
        [0.25, 0.25],
        index=pd.to_datetime(["2026-01-02", "2026-01-04"]),
    )

    prices_pen = to_base_prices(prices_usd, fx_pen_usd)
    assert list(prices_pen.index.strftime("%Y-%m-%d")) == [
        "2026-01-02",
        "2026-01-03",
        "2026-01-04",
    ]
    assert prices_pen.loc[pd.Timestamp("2026-01-02"), "VWRA"] == pytest.approx(102.0 / 0.25)
    # 2026-01-03 hereda 0.25 por ffill
    assert prices_pen.loc[pd.Timestamp("2026-01-03"), "VWRA"] == pytest.approx(104.0 / 0.25)


def test_simulator_and_tournament_denominate_pen(tmp_path: Path) -> None:
    market_db = _seed_market_db(tmp_path / "market.db", n_days=220, fx_end=0.25)

    res_usd = simulate_from_market_db(
        market_db,
        {"VWRA": 0.80, "AGGU": 0.20},
        initial_cash=1500.0,
        policy_path="tests/fixtures/politica_pen.yaml",
        denominate="USD",
    )
    res_pen = simulate_from_market_db(
        market_db,
        {"VWRA": 0.80, "AGGU": 0.20},
        initial_cash=1500.0,
        policy_path="tests/fixtures/politica_pen.yaml",
        denominate="PEN",
    )
    # Como el sol se depreció (0.30 -> 0.25 PEN/USD), el retorno en PEN es mayor que en USD.
    assert res_pen.total_return > res_usd.total_return + 0.15

    tour_usd = run_strategy_tournament_from_db(
        market_db,
        policy_path="tests/fixtures/politica_pen.yaml",
        train_window=60,
        test_window=30,
        initial_cash=1500.0,
        denominate="USD",
    )
    tour_pen = run_strategy_tournament_from_db(
        market_db,
        policy_path="tests/fixtures/politica_pen.yaml",
        train_window=60,
        test_window=30,
        initial_cash=1500.0,
        denominate="PEN",
    )
    usd_bench = next(e for e in tour_usd.entries if e.strategy_name == "benchmark_politica")
    pen_bench = next(e for e in tour_pen.entries if e.strategy_name == "benchmark_politica")
    assert pen_bench.total_return > usd_bench.total_return


def test_simulation_lab_fx_spread_benchmark_pen_and_cash_yield(tmp_path: Path) -> None:
    market_db = _seed_market_db(tmp_path / "market.db", n_days=90, fx_end=0.28)
    journal_db = init_journal_db(tmp_path / "journal.db")
    lance_dir = tmp_path / "lancedb"

    sim_no_spread = create_pen_simulation(
        capital_pen=1500.0,
        start_date="2025-01-02",
        market_db=market_db,
        journal_db=journal_db,
        policy_path="tests/fixtures/politica_pen.yaml",
        target_weights={"VWRA": 0.80, "AGGU": 0.20},
        fee_pct=0.001,
        fx_spread_pct=0.0,
    )
    sim_with_spread = create_pen_simulation(
        capital_pen=1500.0,
        start_date="2025-01-02",
        market_db=market_db,
        journal_db=journal_db,
        policy_path="tests/fixtures/politica_pen.yaml",
        target_weights={"VWRA": 0.80, "AGGU": 0.20},
        fee_pct=0.001,
        fx_spread_pct=0.004,
    )
    assert sim_with_spread.capital_usd < sim_no_spread.capital_usd

    rev_spread = evaluate_simulation(
        sim_with_spread.id,
        end_date="2025-05-05",
        market_db=market_db,
        journal_db=journal_db,
        lancedb_path=lance_dir,
        policy_path="tests/fixtures/politica_pen.yaml",
        fx_spread_pct=0.004,
        pen_cash_yield_anual=0.05,
        embedder=_FakeEmbedder(),
        llm_client=_FakeLLMClient(),
    )
    attr = rev_spread.attribution
    assert attr["fx_spread_pct"] == pytest.approx(0.004)
    assert attr["pen_cash_yield_anual"] == pytest.approx(0.05)
    assert attr["do_nothing_return_pen"] > 0.0
    assert attr["benchmark_return_pen"] is not None
    assert attr["excess_vs_benchmark_pen"] == pytest.approx(
        round(attr["actual_return_pen"] - attr["benchmark_return_pen"], 6)
    )


def test_optimizer_includes_fx_spread_under_pen_policy_fixture() -> None:
    target = {
        "VWRA": 0.70,
        "AGGU": 0.15,
        "IGLN": 0.05,
        "DTLA": 0.05,
        "IUIT": 0.05,
    }
    positions = {k: v * 1000.0 for k, v in target.items()}

    # Caso dentro del límite: fee 0.1% + fx_spread 0.4% = 0.50% <= costo_operacion_max_pct (0.50%).
    plan_ok = compute_rebalance_plan(
        positions_base=positions,
        target_weights=target,
        contribution_base=1500.0,
        fee_pct=0.001,
        policy_path="tests/fixtures/politica_pen.yaml",
    )
    assert plan_ok.validation.approved is True
    assert all(o.cost_pct == pytest.approx(0.005) for o in plan_ok.orders)

    # Caso excedido: fee 0.1% + fx_spread explícito 0.45% = 0.55% > 0.50% -> TRADE_COST_EXCEEDED.
    plan_bad = compute_rebalance_plan(
        positions_base=positions,
        target_weights=target,
        contribution_base=1500.0,
        fee_pct=0.001,
        fx_spread_pct=0.0045,
        policy_path="tests/fixtures/politica_pen.yaml",
    )
    assert plan_bad.validation.approved is False
    assert any(a.code == "TRADE_COST_EXCEEDED" for a in plan_bad.validation.alerts)
    assert all(o.within_cost_limit is False for o in plan_bad.orders)


def test_policy_nivel3_d1_d5_alignment() -> None:
    policy = load_policy("config/politica.yaml")
    assert policy["moneda_base"] == "PEN"
    assert policy["costo_operacion_max_pct"] == pytest.approx(0.0065)
    assert policy["costo_operacion_incluye_fx"] is True
    assert policy["aporte_minimo_pen"] == 3000
    assert policy["costos"]["fee_pct"] == pytest.approx(0.0005)
    assert policy["costos"]["min_fee_usd"] == pytest.approx(1.90)
    assert policy["liquidez_meses_gasto"] == 6
    assert policy["fx"]["fuente_referencia"] == "bcrp_interbancario"
    assert policy["fx"]["spread_compra_pct"] == pytest.approx(0.0035)
    assert policy["fx"]["spread_venta_pct"] == pytest.approx(0.0035)
    assert policy["liquidez"]["meses_gasto"] == 6
    assert policy["liquidez"]["haircut_etf_usd_pct"] == pytest.approx(0.10)

    ips_md = Path("config/politica_inversion.md").read_text(encoding="utf-8")
    assert "Moneda base de referencia y consolidación:** `PEN`" in ips_md
    assert "benchmark pasivo 80/20** consolidado y medido en `PEN`" in ips_md
    assert "Moneda base de referencia y consolidación:** `USD`" not in ips_md
    assert "en `USD`:" not in ips_md
    assert "S/ 3,000" in ips_md
    assert "0.35%" in ips_md
    assert "0.65%" in ips_md
    assert "haircut de 10%" in ips_md


def test_validator_d4_ib01_haircut_10_pct(tmp_path: Path) -> None:
    personal_db = init_personal_db(tmp_path / "personal.db", moneda_base="PEN")
    with sqlite3.connect(personal_db) as conn:
        conn.execute(
            "INSERT INTO accounts (account_id, name, account_type, currency, is_liquid) "
            "VALUES ('ibk_pen', 'Interbank PEN', 'bank', 'PEN', 1)"
        )
        conn.execute(
            "INSERT INTO accounts (account_id, name, account_type, currency, is_liquid) "
            "VALUES ('ibkr', 'IBKR', 'broker', 'USD', 0)"
        )
        conn.execute(
            "INSERT INTO fx_reference (currency, moneda_base, rate_to_base, as_of_date) "
            "VALUES ('USD', 'PEN', 3.25, '2026-12-08')"
        )
        # Gasto mensual base = 1000 PEN
        conn.execute(
            "INSERT INTO transactions (tx_hash, date, account_id, tx_type, category, amount, currency) "
            "VALUES ('tx_gasto', '2026-12-01', 'ibk_pen', 'expense', 'hogar', -1000.0, 'PEN')"
        )
        # Caja PEN = 5400 PEN (5.4 meses); IB01 = 200 USD * 3.25 = 650 PEN (0.65 meses nominal -> 6.05 meses)
        # Con haircut 10% sobre IB01: 5400 + 650*0.90 = 5985 PEN = 5.985 meses < 6.0 -> BLOQUEADO por liquidez.
        conn.execute(
            "INSERT INTO cash_balances (account_id, currency, balance, as_of_date) "
            "VALUES ('ibk_pen', 'PEN', 5400.0, '2026-12-08')"
        )
        conn.execute(
            "INSERT INTO positions (account_id, ticker, bloque, quantity, avg_cost, market_price, currency, ter, as_of_date) "
            "VALUES ('ibkr', 'IB01', 'liquidez', 2.0, 100.0, 100.0, 'USD', 0.0007, '2026-12-08')"
        )
        conn.execute(
            "INSERT INTO positions (account_id, ticker, bloque, quantity, avg_cost, market_price, currency, ter, as_of_date) "
            "VALUES ('ibkr', 'VWRA', 'nucleo', 8.0, 100.0, 100.0, 'USD', 0.0022, '2026-12-08')"
        )
        conn.execute(
            "INSERT INTO positions (account_id, ticker, bloque, quantity, avg_cost, market_price, currency, ter, as_of_date) "
            "VALUES ('ibkr', 'AGGU', 'nucleo', 2.0, 100.0, 100.0, 'USD', 0.0010, '2026-12-08')"
        )
        conn.commit()

    # Nota: VWRA/AGGU en nucleo 80/20 suma 100% > 90%; agregamos satélite permitido IGLN 10%? No, max_por_activo=5%, mejor VWRA 65%, AGGU 20%, IGLN 5%, IUIT 5%, DTLA 5%.
    with sqlite3.connect(personal_db) as conn:
        conn.execute("UPDATE positions SET quantity = 6.5 WHERE ticker = 'VWRA'")
        for sat in ("IGLN", "IUIT", "DTLA"):
            conn.execute(
                "INSERT INTO positions (account_id, ticker, bloque, quantity, avg_cost, market_price, currency, ter, as_of_date) "
                "VALUES ('ibkr', ?, 'satelites', 0.5, 100.0, 100.0, 'USD', 0.0012, '2026-12-08')",
                (sat,),
            )
        conn.commit()

    targets = {"VWRA": 0.65, "AGGU": 0.20, "IGLN": 0.05, "IUIT": 0.05, "DTLA": 0.05}
    res_fail = validate_from_personal_db(
        personal_db,
        policy_path="config/politica.yaml",
        target_weights=targets,
    )
    assert res_fail.approved is False
    assert [a.code for a in res_fail.alerts] == ["LIQUIDITY_BELOW_MIN"]
    assert res_fail.summary["liquidity_months"] == pytest.approx(5.985, abs=1e-4)

    # Subimos caja PEN en S/ 100 -> 5500 + 585 = 6085 PEN = 6.085 meses >= 6.0 -> APROBADO.
    with sqlite3.connect(personal_db) as conn:
        conn.execute("UPDATE cash_balances SET balance = 5500.0 WHERE account_id = 'ibk_pen'")
        conn.commit()

    res_ok = validate_from_personal_db(
        personal_db,
        policy_path="config/politica.yaml",
        target_weights=targets,
    )
    assert res_ok.approved is True
    assert res_ok.alerts == []
    assert res_ok.summary["liquidity_months"] == pytest.approx(6.085, abs=1e-4)
