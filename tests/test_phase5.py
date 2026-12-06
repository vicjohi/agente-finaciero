"""Pruebas unitarias offline para Fase 5 (Paper Trading sin conexión real a IBKR)."""

from __future__ import annotations

import csv
import sqlite3
from pathlib import Path

import pytest

from src.agent import llm
from src.broker.ibkr_client import (
    BrokerOrderAck,
    BrokerOrderRequest,
    IBKRGatewayClient,
    LiveTradingBlockedError,
    assert_paper_trading_mode,
)
from src.broker.paper_executor import execute_rebalance_plan
from src.db.journal import (
    get_recent_alerts,
    get_recent_decisions,
    get_recent_paper_orders,
)
from src.engine.optimizer import compute_rebalance_plan
from src.jobs.ingest_personal import ingest_csv_files, upsert_fx_reference
from src.jobs.run_paper import main as run_paper_main, run_paper_cycle
from src.jobs.sync_market import sync_etf_metadata, upsert_prices

ROOT_DIR = Path(__file__).resolve().parent.parent
FIXTURES_DIR = ROOT_DIR / "tests" / "fixtures"
POLICY_YAML = ROOT_DIR / "config" / "politica.yaml"
PRICES_CSV = FIXTURES_DIR / "sample_market_prices.csv"
TRANSACTIONS_CSV = FIXTURES_DIR / "sample_transactions.csv"


class _MockBrokerClient:
    """Cliente IBKR simulado en memoria para pruebas offline."""

    def __init__(self) -> None:
        self.connected = False
        self.disconnected = False
        self.orders: list[BrokerOrderRequest] = []

    def connect(self) -> None:
        self.connected = True

    def disconnect(self) -> None:
        self.disconnected = True

    def place_order(self, order: BrokerOrderRequest) -> BrokerOrderAck:
        self.orders.append(order)
        return BrokerOrderAck(
            broker_order_id=f"PAPER-{len(self.orders)}",
            ticker=order.ticker,
            action=order.action,
            quantity=order.quantity,
            status="submitted_paper",
            message="Orden simulada en mock paper",
        )


def _seed_databases(tmp_path: Path) -> tuple[Path, Path, Path]:
    personal_db = tmp_path / "personal.db"
    market_db = tmp_path / "market.db"
    journal_db = tmp_path / "journal.db"

    ingest_csv_files([TRANSACTIONS_CSV], db_path=personal_db, policy_path=POLICY_YAML)
    upsert_fx_reference(
        personal_db,
        [{"currency": "PEN", "rate_to_base": 0.27, "as_of_date": "2026-11-30"}],
        moneda_base="USD",
    )

    sync_etf_metadata(market_db, policy_path=POLICY_YAML)
    with PRICES_CSV.open("r", encoding="utf-8", newline="") as fh:
        upsert_prices(market_db, list(csv.DictReader(fh)))

    return personal_db, market_db, journal_db


def test_bloquea_trading_mode_no_paper_y_puerto_live(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    journal_db = tmp_path / "journal.db"
    mock_client = _MockBrokerClient()

    # 1. Bloqueo directo en assert_paper_trading_mode e IBKRGatewayClient.
    for invalid_mode in ("live", "prod", ""):
        monkeypatch.setenv("TRADING_MODE", invalid_mode)
        with pytest.raises(LiveTradingBlockedError):
            assert_paper_trading_mode()
        with pytest.raises(LiveTradingBlockedError):
            IBKRGatewayClient(port=4004)

    # 2. Bloqueo de puerto real (4001 / 7496) aun con TRADING_MODE=paper.
    monkeypatch.setenv("TRADING_MODE", "paper")
    for live_port in (4001, 7496):
        with pytest.raises(LiveTradingBlockedError):
            assert_paper_trading_mode(port=live_port)
        with pytest.raises(LiveTradingBlockedError):
            IBKRGatewayClient(port=live_port)

    # 3. Bloqueo en execute_rebalance_plan cuando TRADING_MODE != paper.
    plan = compute_rebalance_plan(
        positions_base={"VWRA": 7000.0, "AGGU": 2000.0, "IUIT": 500.0, "IGLN": 500.0},
        target_weights={"VWRA": 0.70, "AGGU": 0.20, "IUIT": 0.05, "IGLN": 0.05},
        contribution_base=1000.0,
        liquidity_base=7000.0,
        monthly_expense_base=1000.0,
        policy_path=POLICY_YAML,
    )
    monkeypatch.setenv("TRADING_MODE", "live")
    with pytest.raises(LiveTradingBlockedError):
        execute_rebalance_plan(
            plan,
            prices_by_ticker={"VWRA": 131.9, "AGGU": 5.76, "IUIT": 47.1, "IGLN": 73.4},
            dry_run=False,
            broker_client=mock_client,
            journal_db=journal_db,
            policy_path=POLICY_YAML,
        )
    assert mock_client.orders == []


def test_bloquea_ejecucion_si_validador_rechaza_liquidez(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRADING_MODE", "paper")
    journal_db = tmp_path / "journal.db"
    mock_client = _MockBrokerClient()

    # Liquidez insuficiente: 3000 USD con gasto mensual de 1000 USD (3 meses < 6 meses).
    plan = compute_rebalance_plan(
        positions_base={"VWRA": 7000.0, "AGGU": 2000.0, "IUIT": 500.0, "IGLN": 500.0},
        target_weights={"VWRA": 0.70, "AGGU": 0.20, "IUIT": 0.05, "IGLN": 0.05},
        contribution_base=500.0,
        liquidity_base=3000.0,
        monthly_expense_base=1000.0,
        policy_path=POLICY_YAML,
    )
    # Fuerza un plan con ordenes pendientes aunque el validador rechazó por liquidez.
    assert plan.validation.approved is False

    # También probamos cuando el plan sí tiene órdenes pero violan la política (ej. fee_pct > max).
    bad_plan = compute_rebalance_plan(
        positions_base={"VWRA": 7000.0, "AGGU": 2000.0, "IUIT": 500.0, "IGLN": 500.0},
        target_weights={"VWRA": 0.70, "AGGU": 0.20, "IUIT": 0.05, "IGLN": 0.05},
        contribution_base=1000.0,
        liquidity_base=3000.0,  # tras reservar 1000 queda en 4 meses (< 6 meses)
        monthly_expense_base=1000.0,
        fee_pct=0.001,
        policy_path=POLICY_YAML,
    )
    # Simulamos un plan con orden directa manteniendo validación rechazada por liquidez (<6m):
    bad_trade_plan = compute_rebalance_plan(
        positions_base={"VWRA": 8000.0, "AGGU": 1000.0, "IUIT": 500.0, "IGLN": 500.0},
        target_weights={"VWRA": 0.70, "AGGU": 0.20, "IUIT": 0.05, "IGLN": 0.05},
        contribution_base=0.0,
        liquidity_base=3000.0,
        monthly_expense_base=1000.0,
        policy_path=POLICY_YAML,
    )
    assert bad_trade_plan.validation.approved is False
    assert len(bad_trade_plan.orders) >= 2

    res = execute_rebalance_plan(
        bad_trade_plan,
        prices_by_ticker={"VWRA": 131.9, "AGGU": 5.76, "IUIT": 47.1, "IGLN": 73.4},
        dry_run=False,
        broker_client=mock_client,
        journal_db=journal_db,
        policy_path=POLICY_YAML,
    )

    assert res.approved is False
    assert res.blocked is True
    assert res.executed is False
    assert mock_client.connected is False
    assert mock_client.orders == []

    alerts = get_recent_alerts(journal_db)
    assert any(a["code"] == "LIQUIDITY_BELOW_MIN" for a in alerts)
    orders = get_recent_paper_orders(journal_db)
    assert len(orders) == len(bad_trade_plan.orders)
    assert all(o["status"] == "blocked_policy" for o in orders)


def test_dry_run_por_defecto_registra_sin_enviar_al_broker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRADING_MODE", "paper")
    personal_db, market_db, journal_db = _seed_databases(tmp_path)
    mock_client = _MockBrokerClient()

    # Ejecución por defecto de run_paper sin --execute -> dry_run=True.
    exit_code = run_paper_main(
        [
            "--contribution",
            "1000",
            "--targets",
            "VWRA=0.66,AGGU=0.20,IUIT=0.045,DTLA=0.045,IGLN=0.05",
            "--personal-db",
            str(personal_db),
            "--market-db",
            str(market_db),
            "--journal-db",
            str(journal_db),
            "--policy",
            str(POLICY_YAML),
        ],
        broker_client=mock_client,
    )

    assert exit_code == 0
    assert mock_client.connected is False
    assert mock_client.orders == []

    decisions = get_recent_decisions(journal_db)
    assert len(decisions) == 1
    assert decisions[0]["status"] == "dry_run"

    recorded = get_recent_paper_orders(journal_db)
    assert len(recorded) >= 1
    assert all(r["dry_run"] == 1 and r["status"] == "dry_run" for r in recorded)
    assert all(r["broker_order_id"] == "" for r in recorded)


def test_execute_en_paper_envia_ordenes_y_registra_en_journal_db(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRADING_MODE", "paper")
    personal_db, market_db, journal_db = _seed_databases(tmp_path)
    mock_client = _MockBrokerClient()

    # Verificar que llm_usage convive intacta con paper_orders.
    llm.record_token_usage(
        db_path=journal_db,
        model="gemini-test",
        prompt_tokens=50,
        completion_tokens=25,
        purpose="phase5_check",
    )

    exit_code = run_paper_main(
        [
            "--execute",
            "--contribution",
            "1000",
            "--targets",
            "VWRA=0.66,AGGU=0.20,IUIT=0.045,DTLA=0.045,IGLN=0.05",
            "--personal-db",
            str(personal_db),
            "--market-db",
            str(market_db),
            "--journal-db",
            str(journal_db),
            "--policy",
            str(POLICY_YAML),
        ],
        broker_client=mock_client,
    )

    assert exit_code == 0
    assert mock_client.connected is True
    assert mock_client.disconnected is True
    assert len(mock_client.orders) >= 1
    assert all(o.quantity > 0 for o in mock_client.orders)

    decisions = get_recent_decisions(journal_db)
    assert decisions[0]["status"] == "executed_paper"

    recorded = get_recent_paper_orders(journal_db)
    assert len(recorded) == len(mock_client.orders)
    assert all(r["dry_run"] == 0 for r in recorded)
    assert all(r["mode"] == "paper" for r in recorded)
    assert all(r["status"] == "submitted_paper" for r in recorded)
    assert all(str(r["broker_order_id"]).startswith("PAPER-") for r in recorded)

    conn = sqlite3.connect(str(journal_db))
    try:
        mode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
        usage_count = conn.execute("SELECT COUNT(*) FROM llm_usage").fetchone()[0]
    finally:
        conn.close()
    assert mode == "delete"
    assert usage_count == 1

    # Comprobar también bloqueo si run_paper_cycle recibe TRADING_MODE=live.
    monkeypatch.setenv("TRADING_MODE", "live")
    with pytest.raises(LiveTradingBlockedError):
        run_paper_cycle(
            personal_db=personal_db,
            market_db=market_db,
            journal_db=journal_db,
            policy_path=POLICY_YAML,
            contribution_base=500.0,
            dry_run=False,
            broker_client=mock_client,
        )
