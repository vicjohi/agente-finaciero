"""Pruebas unitarias deterministas para decision_gate.py y data-quality-gate."""

from __future__ import annotations

import csv
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import pytest

from src.engine.decision_gate import (
    BLOQUEADO,
    NO_ACTUAR,
    PROPONER,
    REPONER_LIQUIDEZ,
    DecisionInput,
    can_execute,
    canonical_orders_for_hash,
    evaluate,
    load_decision_thresholds,
    proposal_hash,
    validate_market_data_quality,
)
from src.engine.optimizer import RebalanceOrder
from src.jobs.sync_market import upsert_fx_rates, upsert_prices

ROOT_DIR = Path(__file__).resolve().parent.parent
DECISION_YAML = ROOT_DIR / "config" / "decision.yaml"
PRICES_CSV = ROOT_DIR / "tests" / "fixtures" / "sample_market_prices.csv"

HOY = date(2026, 1, 15)
POLICY = {"liquidez_meses_gasto": 6, "banda_rebalanceo": 0.05, "costo_operacion_max_pct": 0.005}
LIMITS = {"max_antiguedad_dias": {"precios": 5, "fx": 5, "personal": 35}}
BASE = DecisionInput(
    as_of=HOY,
    price_dates={"AAA": HOY},
    required_tickers=("AAA",),
    fx_date=HOY,
    personal_date=HOY,
    liquidity_months=8,
    max_drift=0.08,
    contribution=0,
    estimated_cost_pct=0.002,
    validator_approved=True,
    simulation_done=True,
)


def status(**changes):
    return evaluate(replace(BASE, **changes), POLICY, LIMITS).status


def test_load_decision_thresholds_config() -> None:
    cfg = load_decision_thresholds(DECISION_YAML)
    assert cfg["max_antiguedad_dias"]["precios"] == 5
    assert cfg["max_antiguedad_dias"]["fx"] == 5
    assert cfg["max_antiguedad_dias"]["personal"] == 35
    assert cfg["calidad_datos"]["max_salto_diario_pct"] == pytest.approx(0.35)


@pytest.mark.parametrize(
    "changes",
    [
        {"price_dates": {}},
        {"price_dates": {"AAA": HOY - timedelta(days=6)}},
        {"price_dates": {"AAA": HOY + timedelta(days=1)}},
        {"required_tickers": ()},
        {"fx_date": None},
        {"personal_date": HOY - timedelta(days=36)},
        {"liquidity_months": float("nan")},
        {"liquidity_months": True},
        {"max_drift": None},
        {"contribution": -1},
        {"estimated_cost_pct": 0.006},
        {"validator_approved": False},
        {"simulation_done": False},
        {"data_quality_errors": ("precio AAA: salto diario anómalo",)},
    ],
)
def test_bloquea(changes) -> None:
    assert status(**changes) == BLOQUEADO


def test_estados_y_opcion_a_liquidez() -> None:
    assert status() == PROPONER
    assert status(liquidity_months=5.9) == REPONER_LIQUIDEZ
    assert status(max_drift=0.05) == NO_ACTUAR
    assert status(max_drift=0.01, contribution=100) == PROPONER

    # Opción A: déficit actual (4.0m), pero el aporte repone a 6.5m -> permite PROPONER el excedente.
    assert status(liquidity_months=4.0, projected_liquidity_months=6.5, contribution=3000) == PROPONER
    # Opción A: déficit actual (4.0m) y el aporte solo alcanza 5.5m -> REPONER_LIQUIDEZ.
    assert status(liquidity_months=4.0, projected_liquidity_months=5.5, contribution=1500) == REPONER_LIQUIDEZ


def test_confirmacion_ligada_a_las_ordenes() -> None:
    result = evaluate(BASE, POLICY, LIMITS)
    orders = [{"ticker": "AAA", "side": "BUY", "qty": 1}]
    token = proposal_hash(orders)
    assert can_execute(result, orders, token)
    assert not can_execute(result, orders, None)
    assert not can_execute(result, [{**orders[0], "qty": 2}], token)
    assert not can_execute(result, [], proposal_hash([]))

    # Conversión canónica desde RebalanceOrder.
    rb_orders = [
        RebalanceOrder(
            ticker="VWRA",
            bloque="nucleo",
            action="BUY",
            amount_base=500.0,
            estimated_cost_base=0.5,
            cost_pct=0.001,
            current_weight=0.70,
            target_weight=0.75,
            post_weight=0.74,
            within_cost_limit=True,
        )
    ]
    canon = canonical_orders_for_hash(rb_orders, {"VWRA": 125.0})
    assert canon == [{"ticker": "VWRA", "action": "BUY", "amount_base": 500.0, "quantity": 4.0}]


def test_validate_market_data_quality_reglas_3_a_5(tmp_path: Path) -> None:
    market_db = tmp_path / "market.db"
    with PRICES_CSV.open("r", encoding="utf-8", newline="") as fh:
        upsert_prices(market_db, list(csv.DictReader(fh)))
    upsert_fx_rates(
        market_db,
        [{"base_currency": "PEN", "quote_currency": "USD", "date": "2026-10-12", "rate": 0.26}],
    )

    thresholds = load_decision_thresholds(DECISION_YAML)
    ok_res = validate_market_data_quality(
        market_db,
        ["VWRA", "AGGU"],
        base_currency="PEN",
        thresholds=thresholds,
        as_of=date(2026, 10, 12),
    )
    assert ok_res["errors"] == ()
    assert ok_res["price_dates"]["VWRA"] == date(2026, 10, 12)
    assert ok_res["fx_date"] == date(2026, 10, 12)

    # Salto diario > 35% y historia insuficiente (<2 observaciones).
    bad_db = tmp_path / "bad_market.db"
    upsert_prices(
        bad_db,
        [
            {"ticker": "VWRA", "date": "2026-10-10", "close": 100.0, "adj_close": 100.0, "currency": "USD"},
            {"ticker": "VWRA", "date": "2026-10-11", "close": 160.0, "adj_close": 160.0, "currency": "USD"},
            {"ticker": "SINGLE", "date": "2026-10-11", "close": 50.0, "adj_close": 50.0, "currency": "USD"},
        ],
    )
    bad_res = validate_market_data_quality(
        bad_db,
        ["VWRA", "SINGLE"],
        base_currency="PEN",
        thresholds=thresholds,
        as_of=date(2026, 10, 11),
    )
    joined = " | ".join(bad_res["errors"])
    assert "salto diario anómalo" in joined
    assert "historia insuficiente" in joined
    assert "tipo de cambio USD/PEN: no disponible" in joined
