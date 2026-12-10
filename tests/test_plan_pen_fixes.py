"""Pruebas unitarias offline para correcciones críticas de PLAN_PEN_V2 (C1-C7, B6-B9)."""

from __future__ import annotations

import csv
import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.broker.paper_executor import prices_in_base
from src.db.journal import (
    get_recent_decisions,
    get_recent_paper_orders,
)
from src.db.schema import connect_sqlite, init_market_db, init_personal_db
from src.engine.batch_sweep import load_untruncated_price_and_fx, run_batch_sweep
from src.engine.decision_gate import BLOQUEADO, validate_market_data_quality
from src.engine.forward_cohort import evaluate_forward_cohort, init_forward_cohort
from src.engine.validator import load_policy
from src.jobs.backup import create_encrypted_backup, decrypt_backup_to_dir, generate_age_keypair
from src.jobs.convert_bank_csv import convert_bank_file
from src.jobs.ingest_personal import ingest_csv_files, rebuild_positions_and_cash
from src.jobs.refresh_fx import mark_positions_to_market, refresh_fx_reference
from src.jobs.run_paper import run_paper_cycle
from src.jobs.sync_market import sync_etf_metadata, upsert_fx_rates, upsert_prices

ROOT_DIR = Path(__file__).resolve().parent.parent
POLICY_YAML = ROOT_DIR / "config" / "politica.yaml"
CATEGORIES_YAML = ROOT_DIR / "config" / "categorias_bancos.yaml"
DECISION_YAML = ROOT_DIR / "config" / "decision.yaml"
COMPOSE_YAML = ROOT_DIR / "compose.yaml"


def _seed_pen_market(market_db: Path, *, with_pen_fx: bool = True) -> None:
    init_market_db(market_db)
    sync_etf_metadata(market_db, policy_path=POLICY_YAML)
    upsert_prices(
        market_db,
        [
            {"ticker": "VWRA", "date": "2026-11-18", "close": 100.0, "adj_close": 100.0, "currency": "USD"},
            {"ticker": "VWRA", "date": "2026-11-20", "close": 100.0, "adj_close": 100.0, "currency": "USD"},
            {"ticker": "AGGU", "date": "2026-11-18", "close": 100.0, "adj_close": 100.0, "currency": "USD"},
            {"ticker": "AGGU", "date": "2026-11-20", "close": 100.0, "adj_close": 100.0, "currency": "USD"},
            {"ticker": "IB01", "date": "2026-11-18", "close": 100.0, "adj_close": 100.0, "currency": "USD"},
            {"ticker": "IB01", "date": "2026-11-20", "close": 100.0, "adj_close": 100.0, "currency": "USD"},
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
                {"base_currency": "PEN", "quote_currency": "USD", "date": "2026-11-20", "rate": 0.27},
                {"base_currency": "EUR", "quote_currency": "USD", "date": "2026-11-20", "rate": 1.08},
            ],
        )


def test_c2_c3_refresh_fx_y_mark_to_market_valoran_en_pen(tmp_path: Path) -> None:
    personal_db = tmp_path / "personal.db"
    market_db = tmp_path / "market.db"
    _seed_pen_market(market_db, with_pen_fx=True)

    # ETF comprado originalmente a US$80; en mercado cerró a US$100; 10 acciones = US$1,000 ≈ S/ 3,703.70.
    tx_csv = tmp_path / "tx.csv"
    tx_csv.write_text(
        "date,account_id,account_name,account_type,is_liquid,tx_type,category,ticker,quantity,price,amount,fee,currency,description\n"
        "2026-11-01,bank_pen,Banco PEN,checking,1,deposit,deposito,,0,0,10000,0,PEN,Liquidez inicial\n"
        "2026-11-02,ibkr_usd,IBKR,brokerage,0,deposit,fondeo,,0,0,2000,0,USD,Fondeo\n"
        "2026-11-05,ibkr_usd,IBKR,brokerage,0,buy,nucleo,VWRA,10,80,800,0,USD,Compra VWRA\n"
        "2026-11-05,ibkr_usd,IBKR,brokerage,0,buy,satelites,DTLA,5,40,200,0,USD,Compra DTLA sin precio nuevo\n",
        encoding="utf-8",
    )
    ingest_csv_files([tx_csv], db_path=personal_db, policy_path=POLICY_YAML, market_db=market_db)

    # Reejecución idempotente de refresh_fx y mark_to_market.
    fx_res = refresh_fx_reference(personal_db, market_db, policy_path=POLICY_YAML)
    assert fx_res["moneda_base"] == "PEN"
    mtm_res = mark_positions_to_market(personal_db, market_db)
    assert mtm_res["updated_tickers"] == ["VWRA"]
    assert mtm_res["stale_tickers"] == ["DTLA"]

    with connect_sqlite(personal_db, read_only=True) as conn:
        vwra = conn.execute("SELECT market_price, as_of_date, valor_mercado_base FROM v_posiciones WHERE ticker = 'VWRA'").fetchone()
        dtla = conn.execute("SELECT market_price, as_of_date FROM positions WHERE ticker = 'DTLA'").fetchone()
    assert float(vwra["market_price"]) == pytest.approx(100.0)
    assert vwra["as_of_date"] == "2026-11-20"
    assert float(vwra["valor_mercado_base"]) == pytest.approx(1000.0 / 0.27, rel=1e-4)
    assert float(dtla["market_price"]) == pytest.approx(40.0)
    assert dtla["as_of_date"] == "2026-11-05"

    # Sin fila PEN/USD en market.db, refresh_fx debe fallar cerrado (no usar 1.0).
    bad_market = tmp_path / "bad_market.db"
    _seed_pen_market(bad_market, with_pen_fx=False)
    with pytest.raises(ValueError, match="PEN/USD"):
        refresh_fx_reference(personal_db, bad_market, policy_path=POLICY_YAML)


def test_c1_cantidad_acciones_en_pen_y_trazabilidad_fx(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRADING_MODE", "paper")
    assert prices_in_base({"VWRA": 100.0}, 0.27, base_currency="PEN")["VWRA"] == pytest.approx(100.0 / 0.27, rel=1e-5)

    personal_db = tmp_path / "personal.db"
    market_db = tmp_path / "market.db"
    journal_db = tmp_path / "journal.db"
    _seed_pen_market(market_db, with_pen_fx=True)

    tx_csv = tmp_path / "tx.csv"
    tx_csv.write_text(
        "date,account_id,account_name,account_type,is_liquid,tx_type,category,ticker,quantity,price,amount,fee,currency,description\n"
        "2026-10-01,bank_pen,Banco PEN,checking,1,deposit,reserva,,0,0,10000,0,PEN,Colchón\n"
        "2026-10-15,bank_pen,Banco PEN,checking,1,expense,vivienda,,0,0,1000,0,PEN,Gasto\n"
        "2026-11-15,bank_pen,Banco PEN,checking,1,expense,vivienda,,0,0,1000,0,PEN,Gasto\n"
        "2026-11-20,ibkr_usd,IBKR,brokerage,0,buy,nucleo,VWRA,6.3,100,630,0,USD,VWRA inicial\n"
        "2026-11-20,ibkr_usd,IBKR,brokerage,0,buy,nucleo,AGGU,1.8,100,180,0,USD,AGGU inicial\n"
        "2026-11-20,ibkr_usd,IBKR,brokerage,0,buy,satelites,IGLN,0.6,100,60,0,USD,IGLN inicial\n"
        "2026-11-20,ibkr_usd,IBKR,brokerage,0,buy,satelites,IUIT,0.6,100,60,0,USD,IUIT inicial\n",
        encoding="utf-8",
    )
    ingest_csv_files([tx_csv], db_path=personal_db, policy_path=POLICY_YAML, market_db=market_db)

    res = run_paper_cycle(
        personal_db=personal_db,
        market_db=market_db,
        journal_db=journal_db,
        policy_path="tests/fixtures/politica_pen.yaml",
        contribution_base=1000.0,
        target_weights={"VWRA": 0.75, "AGGU": 0.15, "IGLN": 0.05, "IUIT": 0.05},
        dry_run=True,
        as_of=date(2026, 11, 20),
        decision_config_path=DECISION_YAML,
        allow_fractional=True,
    )
    assert res.approved is True
    orders = get_recent_paper_orders(journal_db, limit=10)
    vwra_order = next(o for o in orders if o["ticker"] == "VWRA" and float(o["amount_base"]) > 0)
    # S/ 1,000 con FX=0.27 y precio US$100 -> 2.7000 acciones (no 10.0).
    assert float(vwra_order["amount_base"]) == pytest.approx(1000.0, abs=0.5)
    assert float(vwra_order["quantity"]) == pytest.approx(2.7, abs=1e-3)
    assert float(vwra_order["amount_usd"]) == pytest.approx(270.0, abs=0.5)
    assert float(vwra_order["fx_pen_usd"]) == pytest.approx(0.27)
    dec = get_recent_decisions(journal_db, limit=1)[0]
    assert dec["metrics"]["fx_snapshot_date"] == "2026-11-20"


def test_c4_gate_fx_por_par_requerido_y_salto_diario(tmp_path: Path) -> None:
    market_db = tmp_path / "market.db"
    _seed_pen_market(market_db, with_pen_fx=False)
    upsert_fx_rates(
        market_db,
        [
            {"base_currency": "PEN", "quote_currency": "USD", "date": "2026-11-01", "rate": 0.27},
            {"base_currency": "EUR", "quote_currency": "USD", "date": "2026-11-20", "rate": 1.08},
        ],
    )
    q = validate_market_data_quality(
        market_db,
        ["VWRA"],
        base_currency="PEN",
        thresholds={"calidad_datos": {"max_salto_diario_pct": 0.20, "min_observaciones_metrica": 2}},
        as_of=date(2026, 11, 20),
    )
    # EUR/USD fresco NO debe enmascarar PEN/USD viejo.
    assert q["fx_date"] == date(2026, 11, 1)

    # Salto diario > 20% en PEN/USD debe reportar error en el gate.
    upsert_fx_rates(
        market_db,
        [{"base_currency": "PEN", "quote_currency": "USD", "date": "2026-11-19", "rate": 0.45}],
    )
    q_jump = validate_market_data_quality(
        market_db,
        ["VWRA"],
        base_currency="PEN",
        thresholds={"calidad_datos": {"max_salto_diario_pct": 0.20, "min_observaciones_metrica": 2}},
        as_of=date(2026, 11, 20),
    )
    assert any("salto diario anómalo" in err for err in q_jump["errors"])


def test_c5_b6_b7_transferencias_internas_hash_n_saldo_y_mediana_6m(tmp_path: Path) -> None:
    raw_csv = tmp_path / "bcp_raw.csv"
    raw_csv.write_text(
        "Fecha;Descripción;Cargo;Abono\n"
        "05/11/2026;Transferencia entre cuentas propias;;500.00\n"
        "05/11/2026;Transferencia entre cuentas propias;500.00;\n"
        "06/11/2026;Starbucks café;18.50;\n"
        "06/11/2026;Starbucks café;18.50;\n",
        encoding="utf-8",
    )
    norm_csv = tmp_path / "bcp_norm.csv"
    convert_bank_file(
        raw_csv,
        norm_csv,
        bank="bcp",
        account_id="bcp_pen",
        currency="PEN",
        categories_path=CATEGORIES_YAML,
        opening_balance=1000.0,
        opening_date="2026-11-01",
    )
    with norm_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert rows[0]["tx_type"] == "deposit"
    assert rows[0]["category"] == "saldo_inicial"
    assert rows[1]["tx_type"] == "transfer_in"
    assert rows[2]["tx_type"] == "transfer_out"

    personal_db = tmp_path / "personal.db"
    s1 = ingest_csv_files([norm_csv], db_path=personal_db, policy_path=POLICY_YAML)
    assert s1["inserted"] == 5
    # Reingestar exactamente el mismo archivo debe ser 100% idempotente.
    s2 = ingest_csv_files([norm_csv], db_path=personal_db, policy_path=POLICY_YAML)
    assert s2["inserted"] == 0
    assert s2["duplicates"] == 5

    with connect_sqlite(personal_db, read_only=True) as conn:
        cash = conn.execute("SELECT balance FROM cash_balances WHERE account_id = 'bcp_pen'").fetchone()
        gasto = conn.execute("SELECT total_gasto_base FROM v_gasto_mensual WHERE year_month = '2026-11'").fetchone()
    # Saldo: 1000 + 500 - 500 - 18.5 - 18.5 = 963.0; gasto = 37.0 (transferencias ignoradas).
    assert float(cash["balance"]) == pytest.approx(963.0)
    assert float(gasto["total_gasto_base"]) == pytest.approx(37.0)

    # tx_type desconocido debe lanzar ValueError al reconstruir caja.
    with connect_sqlite(personal_db, read_only=False) as conn:
        conn.execute(
            """
            INSERT INTO transactions (tx_hash, date, account_id, tx_type, amount, currency)
            VALUES ('bad_hash', '2026-11-10', 'bcp_pen', 'tipo_inventado', 100.0, 'PEN')
            """
        )
        with pytest.raises(ValueError, match="tx_type desconocido"):
            rebuild_positions_and_cash(conn)

    # Mediana de últimos 6 meses en v_liquidez_meses (mes antiguo extremo no debe sesgar).
    liq_db = tmp_path / "liq.db"
    init_personal_db(liq_db, moneda_base="PEN")
    with connect_sqlite(liq_db, read_only=False) as conn:
        conn.execute("INSERT INTO accounts (account_id, name, account_type, currency, is_liquid) VALUES ('a1', 'A1', 'checking', 'PEN', 1)")
        conn.execute("INSERT INTO cash_balances (account_id, currency, balance, as_of_date) VALUES ('a1', 'PEN', 6000.0, '2026-11-30')")
        monthly = [
            ("2026-01-10", 50000.0),  # antiguo > 6m, fuera de ventana
            ("2026-06-10", 1000.0),
            ("2026-07-10", 1000.0),
            ("2026-08-10", 1000.0),
            ("2026-09-10", 1000.0),
            ("2026-10-10", 1000.0),
            ("2026-11-10", 2000.0),
        ]
        for idx, (dt, amt) in enumerate(monthly):
            conn.execute(
                "INSERT INTO transactions (tx_hash, date, account_id, tx_type, amount, currency) VALUES (?, ?, 'a1', 'expense', ?, 'PEN')",
                (f"h_{idx}", dt, amt),
            )
    with connect_sqlite(liq_db, read_only=True) as conn:
        liq = conn.execute("SELECT gasto_mensual_promedio_base, meses_liquidez FROM v_liquidez_meses").fetchone()
    assert float(liq["gasto_mensual_promedio_base"]) == pytest.approx(1000.0)
    assert float(liq["meses_liquidez"]) == pytest.approx(6.0)


def test_c6_c7_batch_sweep_sin_bfill_y_riesgo_pen_y_forward_liquidation(tmp_path: Path) -> None:
    market_db = tmp_path / "market.db"
    journal_db = tmp_path / "journal.db"
    init_market_db(market_db)
    sync_etf_metadata(market_db, policy_path=POLICY_YAML)

    dates = pd.bdate_range("2025-01-02", "2026-04-30")
    fx_start = pd.Timestamp("2025-06-02")
    price_rows = []
    fx_rows = []
    for dt in dates:
        dt_str = dt.strftime("%Y-%m-%d")
        for t in ("VWRA", "AGGU", "IB01"):
            price_rows.append({"ticker": t, "date": dt_str, "close": 100.0, "adj_close": 100.0, "currency": "USD"})
        if dt >= fx_start:
            # Sube FX_PEN_USD (PEN se aprecia) -> activo plano en USD cae en PEN -> mdd_pen < 0.
            rate = 0.27 if dt < pd.Timestamp("2025-11-03") else 0.30
            fx_rows.append({"base_currency": "PEN", "quote_currency": "USD", "date": dt_str, "rate": rate})
    upsert_prices(market_db, price_rows)
    upsert_fx_rates(market_db, fx_rows)

    prices, fx_series, vix_series, caveats = load_untruncated_price_and_fx(market_db)
    # C7: no debe existir bfill antes de fx_start.
    assert prices.index.min() >= fx_start
    assert fx_series.notna().all()

    sweep = run_batch_sweep(
        prices,
        fx_series,
        policy=load_policy(POLICY_YAML),
        vix_series=vix_series,
        data_caveats=caveats,
        capital_pen=1500.0,
        horizons=(90,),
        n_portfolios=12,
        step_days=45,
        journal_db=journal_db,
        persist=True,
    )
    # C6: activo plano en USD (100.0) con apreciación de PEN debe mostrar p90_max_drawdown negativo en PEN.
    ib01 = next(r for r in sweep.results if r.portfolio_id == "BASE_IB01_LIQ")
    assert ib01.p90_max_drawdown < -0.05

    init_forward_cohort(
        name="cohorte_liq_test",
        market_db=market_db,
        journal_db=journal_db,
        sweep_id=sweep.sweep_id,
        horizon_days=90,
        start_date="2025-10-01",
        capital_pen=1500.0,
    )
    rep = evaluate_forward_cohort("cohorte_liq_test", market_db=market_db, journal_db=journal_db)
    ib01_live = next(r for r in rep["portfolios"] if r["portfolio_id"] == "BASE_IB01_LIQ")
    assert ib01_live["liquidation_value_pen"] < ib01_live["current_value_pen"]
    assert ib01_live["liquidation_return_pen"] < ib01_live["return_pen"]


def test_b8_b9_e2_compose_y_backup_con_lancedb(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if COMPOSE_YAML.is_file():
        cfg = yaml.safe_load(COMPOSE_YAML.read_text(encoding="utf-8"))
        services = cfg["services"]
        assert "convert" in services
        assert services["convert"]["profiles"] == ["convert"]
        assert set(services["ib-gateway"]["networks"]) == {"broker_net", "egress"}
        assert services["executor"]["networks"] == ["broker_net"]
        assert cfg["networks"]["broker_net"]["internal"] is True

    pub, priv = generate_age_keypair()
    monkeypatch.setenv("AGE_PUBLIC_KEY", pub)
    p_db = tmp_path / "personal.db"
    init_personal_db(p_db, moneda_base="PEN")
    lance_dir = tmp_path / "lancedb"
    (lance_dir / "documents.lance").mkdir(parents=True, exist_ok=True)
    (lance_dir / "documents.lance" / "meta.txt").write_text("rag_ok", encoding="utf-8")

    bkp = create_encrypted_backup(
        output_dir=tmp_path / "backups",
        personal_db=p_db,
        journal_db=tmp_path / "no_j.db",
        market_db=tmp_path / "no_m.db",
        lancedb_path=lance_dir,
        timestamp=datetime(2026, 12, 9, 1, 0, tzinfo=timezone.utc),
    )
    assert bkp["lancedb_files"] == 1
    restored = tmp_path / "restored"
    decrypt_backup_to_dir(bkp["output_file"], private_key=priv, dest_dir=restored)
    assert (restored / "lancedb" / "documents.lance" / "meta.txt").read_text(encoding="utf-8") == "rag_ok"
