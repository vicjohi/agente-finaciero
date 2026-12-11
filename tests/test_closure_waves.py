"""Pruebas offline integrales para las Olas 2–5 y P3 (P0-1, P1-1..4, P2-2..6, P3)."""

from __future__ import annotations

import math
import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from src.agent.orchestrator import answer_question
from src.broker.ibkr_client import BrokerOrderAck, BrokerOrderRequest, load_contracts_config
from src.db.journal import get_recent_data_health_logs
from src.db.schema import connect_sqlite, init_market_db, init_personal_db
from src.db.timescale import build_timescale_dsn, ensure_timescale_schema, load_init_sql
from src.engine.batch_sweep import load_untruncated_price_and_fx, run_batch_sweep
from src.engine.decision_gate import NO_ACTUAR, PROPONER, validate_market_data_quality
from src.engine.forward_cohort import (
    evaluate_forward_cohort,
    init_forward_cohort,
    render_forward_markdown,
)
from src.engine.optimizer import compute_rebalance_plan, resolve_cost_config
from src.engine.simulation_lab import run_strategy_tournament_from_db
from src.engine.simulator import simulate_from_market_db, simulate_portfolio
from src.engine.validator import load_policy, load_target_portfolio
from src.jobs.backup import (
    create_encrypted_backup,
    generate_age_keypair,
    prune_old_backups,
    verify_backup_restore,
)
from src.jobs.data_health import check_data_health
from src.jobs.ingest_personal import ingest_csv_files
from src.jobs.run_paper import run_paper_cycle
from src.jobs.sync_market import sync_etf_metadata, upsert_fx_rates, upsert_prices
from src.jobs.sync_market_multi import sync_market_multi

ROOT_DIR = Path(__file__).resolve().parent.parent
POLICY_YAML = ROOT_DIR / "config" / "politica.yaml"
POLICY_MD = ROOT_DIR / "config" / "politica_inversion.md"
OBJETIVO_YAML = ROOT_DIR / "config" / "objetivo.yaml"
CONTRATOS_YAML = ROOT_DIR / "config" / "contratos.yaml"
DECISION_YAML = ROOT_DIR / "config" / "decision.yaml"
MERCADOS_YAML = ROOT_DIR / "config" / "mercados.yaml"
RUBROS_YAML = ROOT_DIR / "config" / "rubros.yaml"
INIT_SQL = ROOT_DIR / "sql" / "timescaledb" / "init.sql"


class _DummyEmbedder:
    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3, 0.4] for _ in texts]


class _FakeOllamaClient:
    def chat(self, *, model: str, messages: list[dict[str, str]]) -> dict:
        return {
            "message": {"role": "assistant", "content": "OK"},
            "prompt_eval_count": 10,
            "eval_count": 5,
        }


class _MockBrokerClient:
    def __init__(self) -> None:
        self.orders: list[BrokerOrderRequest] = []

    def connect(self) -> None:
        return None

    def disconnect(self) -> None:
        return None

    def place_order(self, order: BrokerOrderRequest) -> BrokerOrderAck:
        self.orders.append(order)
        return BrokerOrderAck(
            broker_order_id=f"MOCK-{len(self.orders)}",
            ticker=order.ticker,
            action=order.action,
            quantity=order.quantity,
            status="Submitted",
        )


def _seed_pen_environment(
    tmp_path: Path,
    *,
    as_of_date: str = "2026-11-20",
    with_long_history: bool = False,
) -> tuple[Path, Path, Path]:
    personal_db = tmp_path / "personal.db"
    market_db = tmp_path / "market.db"
    journal_db = tmp_path / "journal.db"

    init_market_db(market_db)
    sync_etf_metadata(market_db, policy_path=POLICY_YAML)

    tickers = ["VWRA", "AGGU", "IUIT", "DTLA", "IGLN", "IB01"]
    if with_long_history:
        dates = pd.bdate_range("2025-09-01", as_of_date)
    else:
        dates = pd.to_datetime(["2026-11-18", as_of_date])

    px_rows: list[dict] = []
    fx_rows: list[dict] = []
    for i, dt in enumerate(dates):
        d_str = dt.strftime("%Y-%m-%d")
        for t in tickers:
            px = 100.0 + (i * 0.05)
            px_rows.append({"ticker": t, "date": d_str, "close": px, "adj_close": px, "currency": "USD"})
        fx_rows.append({"base_currency": "PEN", "quote_currency": "USD", "date": d_str, "rate": 0.27})
    upsert_prices(market_db, px_rows)
    upsert_fx_rates(market_db, fx_rows)

    tx_csv = tmp_path / "tx.csv"
    tx_csv.write_text(
        "date,account_id,account_name,account_type,is_liquid,tx_type,category,ticker,quantity,price,amount,fee,currency,description\n"
        "2026-10-01,bank_pen,Banco PEN,checking,1,deposit,reserva,,0,0,15000,0,PEN,Colchon\n"
        "2026-10-15,bank_pen,Banco PEN,checking,1,expense,vivienda,,0,0,1000,0,PEN,Gasto oct\n"
        "2026-11-15,bank_pen,Banco PEN,checking,1,expense,vivienda,,0,0,1000,0,PEN,Gasto nov\n"
        f"{as_of_date},ibkr_usd,IBKR,brokerage,0,buy,nucleo,VWRA,66,100,6600,0,USD,VWRA\n"
        f"{as_of_date},ibkr_usd,IBKR,brokerage,0,buy,nucleo,AGGU,20,100,2000,0,USD,AGGU\n"
        f"{as_of_date},ibkr_usd,IBKR,brokerage,0,buy,satelites,IUIT,4.5,100,450,0,USD,IUIT\n"
        f"{as_of_date},ibkr_usd,IBKR,brokerage,0,buy,satelites,DTLA,4.5,100,450,0,USD,DTLA\n"
        f"{as_of_date},ibkr_usd,IBKR,brokerage,0,buy,satelites,IGLN,5,100,500,0,USD,IGLN\n",
        encoding="utf-8",
    )
    ingest_csv_files([tx_csv], db_path=personal_db, policy_path=POLICY_YAML, market_db=market_db)
    return personal_db, market_db, journal_db


def test_p0_1_objetivo_validado_y_hash_identico_orchestrator_vs_run_paper(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRADING_MODE", "paper")
    policy = load_policy(POLICY_YAML)

    # Objetivo 80/20 sin satélites debe ser rechazado con NUCLEO_ABOVE_MAX.
    bad_obj = tmp_path / "bad_obj.yaml"
    bad_obj.write_text("pesos_objetivo:\n  VWRA: 0.80\n  AGGU: 0.20\n", encoding="utf-8")
    with pytest.raises(ValueError, match="NUCLEO_ABOVE_MAX"):
        load_target_portfolio(bad_obj, policy=policy)

    # Falta de archivo debe fallar cerrado.
    with pytest.raises(FileNotFoundError):
        load_target_portfolio(tmp_path / "inexistente.yaml", policy=policy)

    valid_obj = load_target_portfolio(OBJETIVO_YAML, policy=policy)
    assert valid_obj == {"VWRA": 0.66, "AGGU": 0.20, "IUIT": 0.045, "DTLA": 0.045, "IGLN": 0.05}

    personal_db, market_db, journal_db = _seed_pen_environment(tmp_path, with_long_history=True)
    paper_res = run_paper_cycle(
        personal_db=personal_db,
        market_db=market_db,
        journal_db=journal_db,
        policy_path=POLICY_YAML,
        objetivo_path=OBJETIVO_YAML,
        contribution_base=100000.0,
        dry_run=True,
        as_of=date(2026, 11, 20),
        decision_config_path=DECISION_YAML,
    )
    agent_res = answer_question(
        "¿Cuál es el plan?",
        personal_db=personal_db,
        market_db=market_db,
        journal_db=journal_db,
        lancedb_path=tmp_path / "lancedb",
        policy_path=POLICY_YAML,
        policy_md_path=POLICY_MD,
        objetivo_path=OBJETIVO_YAML,
        contribution_base=100000.0,
        embedder=_DummyEmbedder(),
        llm_client=_FakeOllamaClient(),
        as_of=date(2026, 11, 20),
        decision_config_path=DECISION_YAML,
    )
    assert paper_res.decision_status == PROPONER
    assert agent_res.decision_gate is not None
    assert agent_res.decision_gate.status == PROPONER
    assert paper_res.proposal_hash == agent_res.proposal_hash
    assert len(paper_res.proposal_hash) == 64


def test_p1_1_costos_unificados_y_aporte_minimo_pen_en_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRADING_MODE", "paper")
    policy = load_policy(POLICY_YAML)
    costs = resolve_cost_config(policy)
    assert costs["fee_pct"] == pytest.approx(0.0005)
    assert costs["slippage_pct"] == pytest.approx(0.0005)
    assert costs["min_fee_usd"] == pytest.approx(1.90)

    # Con S/ 1,500 en 1 ETF (FX=0.27 -> min_fee_usd=1.90 -> ~S/7.04 = 0.469% + 0.05% + 0.35% = ~0.869% > 0.65%).
    plan_small = compute_rebalance_plan(
        positions_base={"VWRA": 6600.0, "AGGU": 2000.0, "IUIT": 450.0, "DTLA": 450.0, "IGLN": 500.0},
        target_weights={"VWRA": 0.66, "AGGU": 0.20, "IUIT": 0.045, "DTLA": 0.045, "IGLN": 0.05},
        contribution_base=1500.0,
        fx_pen_usd=0.27,
        policy=policy,
    )
    assert plan_small.orders[0].cost_pct >= 0.008

    personal_db, market_db, journal_db = _seed_pen_environment(tmp_path)
    res_small = run_paper_cycle(
        personal_db=personal_db,
        market_db=market_db,
        journal_db=journal_db,
        policy_path=POLICY_YAML,
        objetivo_path=OBJETIVO_YAML,
        contribution_base=1500.0,
        dry_run=True,
        as_of=date(2026, 11, 20),
        decision_config_path=DECISION_YAML,
    )
    assert res_small.decision_status == NO_ACTUAR

    # Aporte de S/ 3,000 con concentración D9/D10 en 1 ETF subponderado (costo ~0.635% <= 0.65% -> PROPONER).
    res_ok = run_paper_cycle(
        personal_db=personal_db,
        market_db=market_db,
        journal_db=journal_db,
        policy_path=POLICY_YAML,
        objetivo_path=OBJETIVO_YAML,
        contribution_base=3000.0,
        allow_sells=False,
        dry_run=True,
        as_of=date(2026, 11, 20),
        decision_config_path=DECISION_YAML,
    )
    assert res_ok.decision_status == PROPONER


def test_p1_2_acciones_enteras_contratos_y_ordenes_limite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRADING_MODE", "paper")
    contracts = load_contracts_config(CONTRATOS_YAML)
    assert contracts["VWRA"]["primaryExchange"] == "LSEETF"
    assert contracts["VWRA"]["allow_fractional"] is False

    personal_db, market_db, journal_db = _seed_pen_environment(tmp_path, with_long_history=True)
    dry = run_paper_cycle(
        personal_db=personal_db,
        market_db=market_db,
        journal_db=journal_db,
        policy_path=POLICY_YAML,
        objetivo_path=OBJETIVO_YAML,
        contribution_base=100000.0,
        dry_run=True,
        as_of=date(2026, 11, 20),
        decision_config_path=DECISION_YAML,
    )
    assert dry.residual_cash_base > 0.0

    mock_broker = _MockBrokerClient()
    exe = run_paper_cycle(
        personal_db=personal_db,
        market_db=market_db,
        journal_db=journal_db,
        policy_path=POLICY_YAML,
        objetivo_path=OBJETIVO_YAML,
        contribution_base=100000.0,
        dry_run=False,
        broker_client=mock_broker,
        confirmed_hash=dry.proposal_hash,
        as_of=date(2026, 11, 20),
        decision_config_path=DECISION_YAML,
    )
    assert exe.executed is True
    assert len(mock_broker.orders) >= 1
    for req in mock_broker.orders:
        assert req.quantity == float(math.floor(req.quantity))
        assert req.primary_exchange == "LSEETF"
        assert req.order_type == "LMT"
        assert req.limit_price is not None and req.limit_price > 0


def test_p1_3_ventana_salto_diario_y_excepciones(tmp_path: Path) -> None:
    market_db = tmp_path / "market.db"
    init_market_db(market_db)
    upsert_prices(
        market_db,
        [
            {"ticker": "VWRA", "date": "2026-01-01", "close": 100.0, "currency": "USD"},
            {"ticker": "VWRA", "date": "2026-01-02", "close": 180.0, "currency": "USD"},  # >35%, pero >120d atrás
            {"ticker": "VWRA", "date": "2026-11-19", "close": 180.0, "currency": "USD"},
            {"ticker": "VWRA", "date": "2026-11-20", "close": 181.0, "currency": "USD"},
        ],
    )
    upsert_fx_rates(
        market_db,
        [{"base_currency": "PEN", "quote_currency": "USD", "date": "2026-11-20", "rate": 0.27}],
    )
    thresholds = yaml.safe_load(DECISION_YAML.read_text(encoding="utf-8"))
    res_old = validate_market_data_quality(
        market_db, ["VWRA"], base_currency="PEN", thresholds=thresholds, as_of=date(2026, 11, 20)
    )
    assert res_old["errors"] == ()

    # Salto reciente dentro de 120d sí bloquea.
    upsert_prices(
        market_db,
        [{"ticker": "VWRA", "date": "2026-11-21", "close": 300.0, "currency": "USD"}],
    )
    res_recent = validate_market_data_quality(
        market_db, ["VWRA"], base_currency="PEN", thresholds=thresholds, as_of=date(2026, 11, 21)
    )
    assert any("salto diario anómalo" in err for err in res_recent["errors"])

    # Excepción auditada lo permite.
    thresholds_exc = {
        **thresholds,
        "calidad_datos": {
            **thresholds["calidad_datos"],
            "excepciones_salto": [{"ticker": "VWRA", "date": "2026-11-21"}],
        },
    }
    res_exc = validate_market_data_quality(
        market_db, ["VWRA"], base_currency="PEN", thresholds=thresholds_exc, as_of=date(2026, 11, 21)
    )
    assert res_exc["errors"] == ()


def test_p1_4_sharpe_anualizado_252_dias() -> None:
    dates = pd.bdate_range("2026-01-01", periods=30)
    vals = [100.0 * (1.002 if i % 2 == 0 else 0.999) for i in range(30)]
    cum = np.cumprod([1.0] + [1.002 if i % 2 == 0 else 0.999 for i in range(1, 30)]) * 100.0
    prices = pd.DataFrame({"VWRA": cum, "AGGU": [100.0] * 30}, index=dates)
    res = simulate_portfolio(
        prices,
        {"VWRA": 0.80, "AGGU": 0.20},
        fees=0.0,
        slippage=0.0,
        benchmark_weights=None,
    )
    # Con tasa libre de riesgo 0 y 252 días, Sharpe debe ser ~ (mean/std)*sqrt(252) y menor que sqrt(365/252)*...
    import vectorbt as vbt
    from src.engine.simulator import build_target_weights_frame

    w = build_target_weights_frame(prices, {"VWRA": 0.80, "AGGU": 0.20}).shift(1)
    pf = vbt.Portfolio.from_orders(
        close=prices, size=w, size_type="targetpercent", init_cash=10_000.0, cash_sharing=True, group_by=True, freq="1D"
    )
    sharpe_365 = float(pf.sharpe_ratio())
    assert res.sharpe_ratio < sharpe_365
    assert res.sharpe_ratio == pytest.approx(float(pf.sharpe_ratio(year_freq="252 days")), abs=1e-5)


def test_p2_2_simulacion_pen_con_spread_y_torneo_pen(tmp_path: Path) -> None:
    market_db = tmp_path / "market.db"
    init_market_db(market_db)
    dates = pd.bdate_range("2025-01-01", periods=220)
    with sqlite3.connect(market_db) as conn:
        for t in ("VWRA", "AGGU", "IB01", "IGLN", "IUIT", "DTLA"):
            for i, dt in enumerate(dates):
                px = 100.0 * (1.0005**i)
                conn.execute(
                    "INSERT INTO prices_daily (ticker, date, open, high, low, close, adj_close, volume, currency, source) VALUES (?, ?, ?, ?, ?, ?, ?, 1000, 'USD', 'test')",
                    (t, dt.strftime("%Y-%m-%d"), px, px, px, px, px),
                )
        for i, dt in enumerate(dates):
            conn.execute(
                "INSERT INTO fx_rates (base_currency, quote_currency, date, rate, source) VALUES ('PEN', 'USD', ?, ?, 'test')",
                (dt.strftime("%Y-%m-%d"), 0.30 - i * 0.0002),
            )
        conn.commit()

    sim_no_spread = simulate_from_market_db(
        market_db, {"VWRA": 0.80, "AGGU": 0.20}, policy_path=POLICY_YAML, denominate="PEN", fx_spread_pct=0.0
    )
    sim_with_spread = simulate_from_market_db(
        market_db, {"VWRA": 0.80, "AGGU": 0.20}, policy_path=POLICY_YAML, denominate="PEN", fx_spread_pct=0.0035
    )
    assert sim_with_spread.total_fees_paid > sim_no_spread.total_fees_paid

    tour = run_strategy_tournament_from_db(
        market_db, policy_path=POLICY_YAML, train_window=60, test_window=30, denominate="PEN"
    )
    assert tour.fees == pytest.approx(0.004)  # 0.0005 fee Tiered + 0.0035 FX spread


def test_p2_3_p2_4_p2_5_timescale_health_log_y_bcrp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TIMESCALE_DSN", raising=False)
    monkeypatch.delenv("TIMESCALE_PASSWORD", raising=False)
    with pytest.raises(ValueError, match="TIMESCALE_PASSWORD"):
        build_timescale_dsn()

    init_sql = load_init_sql(INIT_SQL)
    assert "add_continuous_aggregate_policy" in init_sql

    class _AutocommitConn:
        def __init__(self) -> None:
            self.autocommit = False
            self.executed: list[str] = []

        def cursor(self):
            outer = self
            class _Cur:
                def execute(self, sql, params=None):
                    assert outer.autocommit is True
                    outer.executed.append(sql)
                def __enter__(self): return self
                def __exit__(self, *a): return None
            return _Cur()

    ac_conn = _AutocommitConn()
    ensure_timescale_schema(sql_path=INIT_SQL, conn=ac_conn)
    assert ac_conn.autocommit is False
    assert any("add_continuous_aggregate_policy" in s for s in ac_conn.executed)

    mercados = yaml.safe_load(MERCADOS_YAML.read_text(encoding="utf-8"))
    bcrp_src = next(s for s in mercados["fx"]["PEN/USD"]["sources"] if s["provider"] == "bcrp")
    assert bcrp_src["series"] == "PD04638PD"

    market_db = tmp_path / "market.db"
    journal_db = tmp_path / "journal.db"
    sync_market_multi(
        db_path=market_db,
        mercados_path=MERCADOS_YAML,
        policy_path=POLICY_YAML,
        journal_db=journal_db,
        tickers=["VWRA"],
        fx_pairs=[("PEN", "USD")],
        price_source_fetcher=lambda t, c, s, p: [{"ticker": t, "date": "2026-12-09", "close": 130.0 if s["provider"] == "yfinance" else 145.0, "source": s["provider"]}],
        fx_source_fetcher=lambda b, q, s, p: [{"base_currency": b, "quote_currency": q, "date": "2026-12-09", "rate": 0.27, "source": s["provider"]}],
    )
    rep = check_data_health(
        market_db=market_db,
        decision_path=DECISION_YAML,
        policy_path=POLICY_YAML,
        rubros_path=RUBROS_YAML,
        journal_db=journal_db,
        include_research=True,
        as_of="2026-12-09",
    )
    assert len(rep["tickers"]) == 34
    logs = get_recent_data_health_logs(journal_db, limit=10)
    assert any(l["status"] == "DIVERGENCE_SKIPPED" and l["ticker"] == "VWRA" for l in logs)
    assert any(l["source_job"] == "data_health" for l in logs)


def test_p2_6_backups_retencion_y_verificacion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pub, priv = generate_age_keypair()
    monkeypatch.setenv("AGE_PUBLIC_KEY", pub)
    p_db = tmp_path / "personal.db"
    init_personal_db(p_db, moneda_base="PEN")
    bkp_dir = tmp_path / "backups"

    for day in (1, 2, 3):
        create_encrypted_backup(
            output_dir=bkp_dir,
            personal_db=p_db,
            journal_db=tmp_path / "no_j.db",
            market_db=tmp_path / "no_m.db",
            timestamp=datetime(2026, 12, day, 12, 0, tzinfo=timezone.utc),
            keep=2,
        )
    kept = sorted(bkp_dir.glob("fin_agent_*.tar.gz.age"))
    assert len(kept) == 2
    assert "20261201" not in kept[0].name
    assert prune_old_backups(bkp_dir, keep=0) == []

    ver = verify_backup_restore(kept[-1], private_key=priv)
    assert ver["ok"] is True
    assert ver["databases"]["personal.db"]["integrity"] == "ok"
    assert ver["databases"]["personal.db"]["journal_mode"] == "delete"


def test_p3_liquidez_mes_parcial_y_cohort_sweep_notas(tmp_path: Path) -> None:
    # 1. v_liquidez_meses excluye el mes en curso cuando hay meses cerrados previos.
    p_db = init_personal_db(tmp_path / "personal.db", moneda_base="PEN")
    cur_ym = datetime.now(timezone.utc).strftime("%Y-%m")
    with sqlite3.connect(p_db) as conn:
        conn.execute("INSERT INTO accounts VALUES ('a1', 'Banco', 'checking', 'PEN', 1)")
        conn.execute("INSERT INTO cash_balances VALUES ('a1', 'PEN', 6000.0, '2026-12-09')")
        conn.execute(
            "INSERT INTO transactions (tx_hash, date, account_id, tx_type, amount, currency) "
            "VALUES ('h1', '2026-10-10', 'a1', 'expense', 1000.0, 'PEN')"
        )
        conn.execute(
            "INSERT INTO transactions (tx_hash, date, account_id, tx_type, amount, currency) "
            "VALUES ('h2', '2026-11-10', 'a1', 'expense', 1000.0, 'PEN')"
        )
        conn.execute(
            "INSERT INTO transactions (tx_hash, date, account_id, tx_type, amount, currency) "
            "VALUES ('h3', ?, 'a1', 'expense', 200.0, 'PEN')",
            (f"{cur_ym}-05",),
        )
        conn.commit()
    with connect_sqlite(p_db, read_only=True) as conn:
        row = conn.execute("SELECT gasto_mensual_promedio_base, meses_liquidez FROM v_liquidez_meses").fetchone()
    assert float(row["gasto_mensual_promedio_base"]) == pytest.approx(1000.0)
    assert float(row["meses_liquidez"]) == pytest.approx(6.0)

    # 2. batch_sweep reporta effective_independent_windows y forward_cohort reporta MDD en PEN + nota.
    market_db = tmp_path / "market.db"
    journal_db = tmp_path / "journal.db"
    init_market_db(market_db)
    sync_etf_metadata(market_db, policy_path=POLICY_YAML)
    dates = pd.bdate_range("2025-01-02", "2026-04-30")
    px_rows, fx_rows = [], []
    for dt in dates:
        d_str = dt.strftime("%Y-%m-%d")
        for t in ("VWRA", "AGGU", "IB01"):
            px_rows.append({"ticker": t, "date": d_str, "close": 100.0, "adj_close": 100.0, "currency": "USD"})
        fx_rows.append({"base_currency": "PEN", "quote_currency": "USD", "date": d_str, "rate": 0.27 if dt < pd.Timestamp("2025-11-03") else 0.30})
    upsert_prices(market_db, px_rows)
    upsert_fx_rates(market_db, fx_rows)

    prices, fx_series, vix_series, caveats = load_untruncated_price_and_fx(market_db)
    sweep = run_batch_sweep(
        prices, fx_series, policy=load_policy(POLICY_YAML), vix_series=vix_series,
        data_caveats=caveats, capital_pen=1500.0, horizons=(90,), n_portfolios=12,
        step_days=45, journal_db=journal_db, persist=True, whole_shares=True,
    )
    assert sweep.summary["effective_independent_windows"] >= 1
    assert "Ventanas independientes efectivas" in sweep.summary_markdown

    init_forward_cohort(
        name="cohorte_p3", market_db=market_db, journal_db=journal_db,
        sweep_id=sweep.sweep_id, horizon_days=90, start_date="2025-10-01",
        capital_pen=1500.0, whole_shares=True,
    )
    rep = evaluate_forward_cohort("cohorte_p3", market_db=market_db, journal_db=journal_db)
    ib01 = next(r for r in rep["portfolios"] if r["portfolio_id"] == "BASE_IB01_LIQ")
    assert ib01["max_drawdown"] < -0.05
    md = render_forward_markdown(rep)
    assert "estimación optimista" in md


def test_ping_check_gemini_forces_gemini_provider_under_hybrid_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.jobs import ping as ping_mod

    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-test-key")
    captured: dict[str, Any] = {}

    def _fake_ask(prompt: str, **kwargs: Any) -> str:
        captured["prompt"] = prompt
        captured.update(kwargs)
        return "OK"

    monkeypatch.setattr(ping_mod, "ask", _fake_ask)
    ok, msg = ping_mod.check_gemini(tmp_path / "journal.db")
    assert ok is True
    assert "OK" in msg
    assert captured["provider"] == "gemini"
    assert captured["light"] is True
    assert captured["purpose"] == "ping"
