"""Pruebas unitarias deterministas offline para torneos walk-forward multi-rubro."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.agent import llm
from src.db.schema import connect_sqlite, init_market_db
from src.engine.optimizer import (
    apply_volatility_regime_filter,
    compute_black_litterman_weights,
    compute_hrp_weights,
    compute_relative_momentum_weights,
    project_core_satellite_weights,
)
from src.engine.simulation_lab import (
    render_tournament_json,
    render_tournament_markdown,
    render_tournament_table,
    run_strategy_tournament,
)
from src.engine.simulator import generate_walk_forward_splits, run_walk_forward_backtest
from src.engine.validator import load_policy
from src.jobs.sim_lab import main as sim_lab_main
from src.jobs.sync_exogenous import upsert_exogenous_series_sqlite
from src.jobs.sync_market import sync_etf_metadata, upsert_prices

ROOT_DIR = Path(__file__).resolve().parent.parent
POLICY_YAML = ROOT_DIR / "config" / "politica.yaml"
RUBROS_YAML = ROOT_DIR / "config" / "rubros.yaml"


def _build_260d_tournament_dataset() -> tuple[pd.DataFrame, pd.Series]:
    dates = pd.bdate_range("2025-10-01", periods=260)
    px = {
        "VWRA": 100.0,
        "AGGU": 50.0,
        "IB01": 100.0,
        "IUIT": 80.0,
        "IGLN": 45.0,
        "DTLA": 35.0,
        "LQDA": 60.0,
    }
    records: list[dict[str, float]] = []
    vix_vals: list[float] = []

    for i in range(260):
        in_crisis = 175 <= i <= 210
        vix = 34.0 if in_crisis else 15.0
        vix_vals.append(vix)

        if i > 0:
            if in_crisis:
                px["VWRA"] *= 0.9965
                px["AGGU"] *= 1.0005
                px["IB01"] *= 1.0002
                px["IUIT"] *= 0.9920
                px["IGLN"] *= 0.9940
                px["DTLA"] *= 0.9960
                px["LQDA"] *= 0.9945
            else:
                px["VWRA"] *= 1.0007 if i % 4 != 0 else 0.9994
                px["AGGU"] *= 1.0002
                px["IB01"] *= 1.00015
                px["IUIT"] *= 1.0014 if i % 5 != 0 else 0.9985
                px["IGLN"] *= 1.0009 if i % 3 != 0 else 0.9990
                px["DTLA"] *= 1.0004 if i % 2 == 0 else 0.9996
                px["LQDA"] *= 1.0005 if i % 3 != 0 else 0.9994

        records.append({k: round(v, 6) for k, v in px.items()})

    prices_df = pd.DataFrame(records, index=dates)
    vix_series = pd.Series(vix_vals, index=dates, name="VIXCLS")
    return prices_df, vix_series


def test_asignadores_deterministas_y_proteccion_nucleo_politica() -> None:
    prices, _ = _build_260d_tournament_dataset()
    sat_cols = ["IUIT", "IGLN", "DTLA", "LQDA"]
    sat_prices = prices[sat_cols].iloc[:120]
    policy = load_policy(POLICY_YAML)

    mom_w = compute_relative_momentum_weights(sat_prices, lookback=40, top_k=2)
    assert len(mom_w) == 2
    assert sum(mom_w.values()) == pytest.approx(1.0, abs=1e-4)

    # Si todos caen, momentum relativo no toma riesgo y devuelve vacío.
    falling = pd.DataFrame(
        {"IUIT": [100.0, 95.0, 90.0], "IGLN": [50.0, 48.0, 45.0]},
        index=pd.bdate_range("2026-01-01", periods=3),
    )
    assert compute_relative_momentum_weights(falling, lookback=2) == {}

    hrp_w = compute_hrp_weights(sat_prices)
    assert set(hrp_w.keys()).issubset(set(sat_cols))
    assert sum(hrp_w.values()) == pytest.approx(1.0, abs=1e-4)
    assert all(math.isfinite(v) and v >= 0 for v in hrp_w.values())

    bl_w = compute_black_litterman_weights(
        sat_prices,
        views={"IUIT": 0.14, "IGLN": 0.08, "DTLA": 0.04, "LQDA": 0.05},
    )
    assert sum(bl_w.values()) == pytest.approx(1.0, abs=1e-4)
    bl_auto = compute_black_litterman_weights(sat_prices)
    assert sum(bl_auto.values()) == pytest.approx(1.0, abs=1e-4)

    # Filtro de régimen VIX transfiere satélites a IB01 sin tocar Núcleo.
    base = {"VWRA": 0.64, "AGGU": 0.16, "IUIT": 0.10, "IGLN": 0.10}
    filtered, risk_off = apply_volatility_regime_filter(
        base,
        satellite_tickers=sat_cols,
        vix_level=32.0,
        vix_threshold=25.0,
        risk_off_scale=0.0,
        defensive_ticker="IB01",
    )
    assert risk_off is True
    assert filtered["VWRA"] == pytest.approx(0.64)
    assert filtered["AGGU"] == pytest.approx(0.16)
    assert filtered["IB01"] == pytest.approx(0.20)
    assert "IUIT" not in filtered and "IGLN" not in filtered

    # Proyección protege Núcleo [0.70, 0.90] y topes Satélite (<= 0.25 total, <= 0.05 por activo).
    projected, validation = project_core_satellite_weights(
        {"VWRA": 0.80, "AGGU": 0.20},
        {"IUIT": 0.70, "IGLN": 0.30},
        policy=policy,
        defensive_ticker="IB01",
    )
    assert validation.approved is True
    assert projected["VWRA"] + projected["AGGU"] == pytest.approx(0.80, abs=1e-4)
    assert projected["IUIT"] <= 0.05 + 1e-6
    assert projected["IGLN"] <= 0.05 + 1e-6
    assert projected["IB01"] == pytest.approx(0.10, abs=1e-4)


def test_walk_forward_sin_lookahead_costos_e_invariancia() -> None:
    prices, vix = _build_260d_tournament_dataset()
    policy = load_policy(POLICY_YAML)

    splits = generate_walk_forward_splits(prices.index, train_window=100, test_window=40)
    assert len(splits) == 4
    for tr_s, tr_e, te_s, te_e in splits:
        assert tr_s < tr_e < te_s < te_e

    with pytest.raises(ValueError, match="Historia insuficiente"):
        generate_walk_forward_splits(prices.index[:80], train_window=60, test_window=40)

    # Costos mayores reducen el retorno neto.
    low_cost = run_walk_forward_backtest(
        prices,
        "momentum_relativo",
        core_weights={"VWRA": 0.80, "AGGU": 0.20},
        satellite_tickers=["IUIT", "IGLN", "DTLA", "LQDA"],
        policy=policy,
        defensive_ticker="IB01",
        vix_series=vix,
        train_window=100,
        test_window=40,
        fees=0.0005,
        slippage=0.0002,
    )
    high_cost = run_walk_forward_backtest(
        prices,
        "momentum_relativo",
        core_weights={"VWRA": 0.80, "AGGU": 0.20},
        satellite_tickers=["IUIT", "IGLN", "DTLA", "LQDA"],
        policy=policy,
        defensive_ticker="IB01",
        vix_series=vix,
        train_window=100,
        test_window=40,
        fees=0.004,
        slippage=0.002,
    )
    assert high_cost.total_fees_paid > low_cost.total_fees_paid
    assert high_cost.total_return < low_cost.total_return

    # Invariancia point-in-time: alterar los últimos 20 días no cambia el backtest hasta día 240.
    cutoff_prices = prices.iloc[:240].copy()
    cutoff_vix = vix.iloc[:240].copy()
    mod_prices = prices.copy()
    mod_prices.iloc[240:] = mod_prices.iloc[240:] * 2.5
    mod_vix = vix.copy()
    mod_vix.iloc[240:] = 80.0

    wf_a = run_strategy_tournament(
        cutoff_prices,
        policy=policy,
        rubros_path=RUBROS_YAML,
        vix_series=cutoff_vix,
        train_window=100,
        test_window=40,
    )
    wf_b = run_strategy_tournament(
        mod_prices.iloc[:240],
        policy=policy,
        rubros_path=RUBROS_YAML,
        vix_series=mod_vix.iloc[:240],
        train_window=100,
        test_window=40,
    )
    assert wf_a.to_dict() == wf_b.to_dict()


def test_torneo_comparativo_ranking_calmar_sortino_mdd_y_regimen_vix() -> None:
    prices, vix = _build_260d_tournament_dataset()
    policy = load_policy(POLICY_YAML)

    report = run_strategy_tournament(
        prices,
        policy=policy,
        rubros_path=RUBROS_YAML,
        vix_series=vix,
        mode="core_satellite",
        train_window=100,
        test_window=40,
        fees=0.001,
        slippage=0.0005,
        rebalance_freq="W",
        vol_threshold=0.18,
        vix_threshold=25.0,
    )
    assert report.core_protected is True
    assert report.scope == "bloque_satelite_protegido"
    assert report.n_folds == 4
    assert len(report.entries) == 6
    assert [e.overall_rank for e in report.entries] == [1, 2, 3, 4, 5, 6]

    by_name = {e.strategy_name: e for e in report.entries}
    assert set(by_name.keys()) == {
        "momentum_relativo",
        "hrp",
        "black_litterman",
        "vol_vix_regime",
        "benchmark_politica",
        "no_hacer_nada",
    }
    assert all(e.policy_compliant for e in report.entries)

    # No hacer nada tiene 0 órdenes, 0 retorno y 0 fees.
    nothing = by_name["no_hacer_nada"]
    assert nothing.orders_count == 0
    assert nothing.total_return == pytest.approx(0.0)
    assert nothing.total_fees_paid == pytest.approx(0.0)
    assert nothing.max_drawdown == pytest.approx(0.0)

    # Filtro de régimen por VIX contiene el drawdown mejor o igual que HRP sin filtro.
    assert abs(by_name["vol_vix_regime"].max_drawdown) <= abs(by_name["hrp"].max_drawdown) + 1e-6

    # Verificar excesos contra benchmark_retorno y contra no hacer nada.
    bench_ret = by_name["benchmark_politica"].total_return
    for e in report.entries:
        assert e.excess_vs_benchmark == pytest.approx(e.total_return - bench_ret, abs=1e-6)
        assert e.excess_vs_do_nothing == pytest.approx(e.total_return, abs=1e-6)
        assert math.isfinite(e.calmar_ratio)
        assert math.isfinite(e.sortino_ratio)

    # Fees sobre costo_operacion_max_pct (0.005) deben rechazarse.
    with pytest.raises(ValueError, match="costo_operacion_max_pct"):
        run_strategy_tournament(
            prices,
            policy=policy,
            vix_series=vix,
            train_window=100,
            test_window=40,
            fees=0.01,
        )

    # Modo laboratorio no protege Núcleo y se etiqueta explícitamente.
    lab_report = run_strategy_tournament(
        prices,
        policy=policy,
        rubros_path=RUBROS_YAML,
        vix_series=vix,
        mode="lab_only",
        train_window=100,
        test_window=40,
    )
    assert lab_report.core_protected is False
    assert lab_report.scope == "laboratorio_no_ejecutable"


def test_cli_torneo_market_db_ro_sin_llm_y_reproducible(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def _forbid_llm(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("No debe llamarse al LLM en el torneo determinista.")

    monkeypatch.setattr(llm, "ask", _forbid_llm)

    prices, vix = _build_260d_tournament_dataset()
    market_db = tmp_path / "market.db"
    init_market_db(market_db)
    sync_etf_metadata(market_db, policy_path=POLICY_YAML)

    price_rows = []
    for dt, row in prices.iterrows():
        dt_str = dt.strftime("%Y-%m-%d")
        for ticker, val in row.items():
            price_rows.append(
                {
                    "ticker": str(ticker),
                    "date": dt_str,
                    "close": float(val),
                    "adj_close": float(val),
                    "volume": 1000.0,
                    "currency": "USD",
                    "source": "synthetic",
                }
            )
    upsert_prices(market_db, price_rows)
    upsert_exogenous_series_sqlite(
        market_db,
        [
            {
                "series_id": "VIXCLS",
                "date": dt.strftime("%Y-%m-%d"),
                "domain": "volatilidad",
                "value": float(val),
                "unit": "index",
                "source": "fred",
            }
            for dt, val in vix.items()
        ],
    )

    out_json = tmp_path / "out" / "tournament.json"
    out_md = tmp_path / "out" / "tournament.md"

    rc1 = sim_lab_main(
        [
            "tournament",
            "--market-db",
            str(market_db),
            "--policy",
            str(POLICY_YAML),
            "--rubros",
            str(RUBROS_YAML),
            "--train-window",
            "100",
            "--test-window",
            "40",
            "--format",
            "table",
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
        ]
    )
    assert rc1 == 0
    stdout_table = capsys.readouterr().out
    assert "TORNEO WALK-FORWARD" in stdout_table
    assert "momentum_relativo" in stdout_table
    assert "vol_vix_regime" in stdout_table
    assert "no_hacer_nada" in stdout_table

    json_1 = out_json.read_text(encoding="utf-8")
    md_1 = out_md.read_text(encoding="utf-8")
    parsed = json.loads(json_1)
    assert parsed["core_protected"] is True
    assert parsed["n_folds"] == 4
    assert "# Torneo Comparativo Walk-Forward" in md_1

    # Segunda ejecución produce salidas byte a byte idénticas.
    rc2 = sim_lab_main(
        [
            "tournament",
            "--market-db",
            str(market_db),
            "--policy",
            str(POLICY_YAML),
            "--rubros",
            str(RUBROS_YAML),
            "--train-window",
            "100",
            "--test-window",
            "40",
            "--format",
            "json",
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
        ]
    )
    assert rc2 == 0
    _ = capsys.readouterr()
    assert out_json.read_text(encoding="utf-8") == json_1
    assert out_md.read_text(encoding="utf-8") == md_1

    with connect_sqlite(market_db, read_only=True) as conn:
        assert str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower() == "delete"
    assert not Path(f"{market_db}-wal").exists()
    assert not Path(f"{market_db}-shm").exists()

    # Renderizadores directos producen texto válido.
    report = run_strategy_tournament(
        prices,
        policy=load_policy(POLICY_YAML),
        rubros_path=RUBROS_YAML,
        vix_series=vix,
        train_window=100,
        test_window=40,
    )
    assert render_tournament_table(report)
    assert render_tournament_markdown(report)
    assert render_tournament_json(report)
