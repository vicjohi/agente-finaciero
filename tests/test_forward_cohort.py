"""Pruebas unitarias offline para cohortes forward-test (90-120 días) con S/ 1,500."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import lancedb
import numpy as np
import pandas as pd
import pytest

from src.db.journal import get_forward_cohort, list_forward_cohorts
from src.db.schema import init_market_db
from src.engine.batch_sweep import load_untruncated_price_and_fx, run_batch_sweep
from src.engine.forward_cohort import (
    evaluate_forward_cohort,
    init_forward_cohort,
    select_cohort_from_sweep,
)
from src.engine.validator import load_policy
from src.jobs.sim_lab import main as sim_lab_main
from src.jobs.sync_market import sync_etf_metadata, upsert_fx_rates, upsert_prices

ROOT_DIR = Path(__file__).resolve().parent.parent
POLICY_YAML = ROOT_DIR / "config" / "politica.yaml"
RUBROS_YAML = ROOT_DIR / "config" / "rubros.yaml"


class _DeterministicHashEmbedder:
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
            vectors.append(
                [v / norm for v in vec] if norm > 0 else [1.0] + [0.0] * (self.dims - 1)
            )
        return vectors


class _FakeOllamaClient:
    def __init__(self, text: str) -> None:
        self.text = text
        self.calls: list[dict[str, Any]] = []

    def chat(self, *, model: str, messages: list[dict[str, str]]) -> dict[str, Any]:
        self.calls.append({"model": model, "messages": messages})
        return {
            "message": {"role": "assistant", "content": self.text},
            "prompt_eval_count": 100,
            "eval_count": 50,
        }


class _FakeGeminiModels:
    def __init__(self, text: str) -> None:
        self.text = text
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        usage = SimpleNamespace(
            prompt_token_count=120,
            candidates_token_count=60,
            total_token_count=180,
        )
        return SimpleNamespace(text=self.text, usage_metadata=usage)


class _FakeGeminiClient:
    def __init__(self, text: str) -> None:
        self.models = _FakeGeminiModels(text=text)


def _seed_market_db_with_forward_window(market_db: Path) -> None:
    init_market_db(market_db)
    sync_etf_metadata(market_db, policy_path=POLICY_YAML)

    dates = pd.bdate_range("2024-01-02", "2026-04-30")
    long_tickers = [
        "VWRA", "IWDA", "CSPX", "EIMI", "AGGU", "IBTA", "IB01",
        "IGLN", "IUIT", "DTLA", "LQDA",
        "XLE", "COPX", "DBA", "XLV", "XLF", "ITA",
    ]
    short_ticker = "EXUS"
    short_start = pd.Timestamp("2025-06-02")

    rng = np.random.default_rng(77)
    levels = {t: 50.0 + idx * 4.0 for idx, t in enumerate(long_tickers)}
    levels[short_ticker] = 42.0
    fx = 0.2700

    price_rows: list[dict[str, Any]] = []
    fx_rows: list[dict[str, Any]] = []

    for i, dt in enumerate(dates):
        dt_str = dt.strftime("%Y-%m-%d")
        if i > 0:
            # Depreciación leve de PEN después de 2026-01-01 para probar fx_contrib_pen > 0.
            drift_fx = -0.0005 if dt >= pd.Timestamp("2026-01-02") else -0.00005
            fx *= 1.0 + float(rng.normal(drift_fx, 0.001))
        fx_rows.append(
            {
                "base_currency": "PEN",
                "quote_currency": "USD",
                "date": dt_str,
                "rate": round(fx, 6),
                "source": "synthetic",
            }
        )
        for t in long_tickers:
            if i > 0:
                drift = 0.00015 if t == "IB01" else 0.0004
                vol = 0.0005 if t == "IB01" else 0.009
                levels[t] *= max(0.5, 1.0 + float(rng.normal(drift, vol)))
            price_rows.append(
                {
                    "ticker": t,
                    "date": dt_str,
                    "close": round(levels[t], 6),
                    "adj_close": round(levels[t], 6),
                    "volume": 1000.0,
                    "currency": "USD",
                    "source": "synthetic",
                }
            )
        if dt >= short_start:
            levels[short_ticker] *= max(0.5, 1.0 + float(rng.normal(0.0003, 0.009)))
            price_rows.append(
                {
                    "ticker": short_ticker,
                    "date": dt_str,
                    "close": round(levels[short_ticker], 6),
                    "adj_close": round(levels[short_ticker], 6),
                    "volume": 900.0,
                    "currency": "USD",
                    "source": "synthetic",
                }
            )

    upsert_prices(market_db, price_rows)
    upsert_fx_rates(market_db, fx_rows)


def test_seleccion_idempotencia_y_evaluacion_forward_35_y_95_dias(
    tmp_path: Path,
) -> None:
    market_db = tmp_path / "market.db"
    journal_db = tmp_path / "journal.db"
    _seed_market_db_with_forward_window(market_db)

    prices, fx_series, vix_series, caveats = load_untruncated_price_and_fx(
        market_db, as_of="2026-01-02"
    )
    policy = load_policy(POLICY_YAML)
    sweep = run_batch_sweep(
        prices,
        fx_series,
        policy=policy,
        rubros_path=RUBROS_YAML,
        vix_series=vix_series,
        data_caveats=caveats,
        capital_pen=1500.0,
        horizons=(90, 120),
        n_portfolios=60,
        step_days=63,
        seed=42,
        journal_db=journal_db,
        persist=True,
    )

    sweep_id, selected = select_cohort_from_sweep(
        journal_db, sweep_id=sweep.sweep_id, horizon_days=120, target_size=24
    )
    assert sweep_id == sweep.sweep_id
    assert len(selected) >= 15
    assert all("EXUS" not in (r["weights"] or {}) for r in selected)
    # Sin pesos duplicados fuera de BASE_PEN_CASH.
    sigs = [
        tuple(sorted((k, round(v, 3)) for k, v in (r["weights"] or {}).items()))
        for r in selected
        if r["portfolio_id"] != "BASE_PEN_CASH"
    ]
    assert len(sigs) == len(set(sigs))

    # Inicializar cohorte en 2026-01-02 y verificar idempotencia en la segunda llamada.
    res1 = init_forward_cohort(
        name="cohorte_test_1500",
        market_db=market_db,
        journal_db=journal_db,
        sweep_id=sweep.sweep_id,
        start_date="2026-01-02",
        capital_pen=1500.0,
        target_size=24,
    )
    assert res1["created"] is True
    assert res1["cohort"]["start_date"] == "2026-01-02"

    res2 = init_forward_cohort(
        name="cohorte_test_1500",
        market_db=market_db,
        journal_db=journal_db,
        sweep_id=sweep.sweep_id,
        start_date="2026-01-02",
        capital_pen=1500.0,
        target_size=24,
    )
    assert res2["created"] is False
    assert len(list_forward_cohorts(journal_db)) == 1
    assert len(res2["cohort"]["portfolios"]) == len(res1["cohort"]["portfolios"])

    # Corte tras ~35 días (2026-02-06).
    rep35 = evaluate_forward_cohort(
        "cohorte_test_1500",
        market_db=market_db,
        journal_db=journal_db,
        as_of="2026-02-06",
    )
    assert rep35["elapsed_days"] == 35
    assert rep35["completed_checkpoints"] == [30]
    assert rep35["next_checkpoint_days"] == 60
    assert rep35["days_to_next_checkpoint"] == 25

    # Corte tras ~95 días (2026-04-07).
    rep95 = evaluate_forward_cohort(
        "cohorte_test_1500",
        market_db=market_db,
        journal_db=journal_db,
        as_of="2026-04-07",
    )
    assert rep95["elapsed_days"] == 95
    assert rep95["completed_checkpoints"] == [30, 60, 90]
    assert rep95["next_checkpoint_days"] == 120
    assert rep95["days_to_next_checkpoint"] == 25
    assert len(json.dumps(rep95["compact_summary"], ensure_ascii=False)) < 4096

    cash_row = next(r for r in rep95["portfolios"] if r["portfolio_id"] == "BASE_PEN_CASH")
    assert cash_row["return_pen"] == pytest.approx(0.0, abs=1e-9)
    assert cash_row["max_drawdown"] == pytest.approx(0.0, abs=1e-9)

    vwra_row = next(r for r in rep95["portfolios"] if r["portfolio_id"] == "BASE_VWRA_100")
    assert vwra_row["fx_contrib_pen"] == pytest.approx(
        vwra_row["return_pen"] - vwra_row["return_usd"], abs=1e-5
    )
    assert vwra_row["live_minus_backtest_pen"] is not None

    conn = sqlite3.connect(str(journal_db))
    try:
        mode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
    finally:
        conn.close()
    assert mode == "delete"
    assert not Path(f"{journal_db}-wal").exists()
    assert not Path(f"{journal_db}-shm").exists()


def test_cli_forward_init_y_forward_report_con_review_hybrid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    market_db = tmp_path / "market.db"
    journal_db = tmp_path / "journal.db"
    lancedb_dir = tmp_path / "lancedb"
    embedder = _DeterministicHashEmbedder()
    _seed_market_db_with_forward_window(market_db)

    prices, fx_series, vix_series, caveats = load_untruncated_price_and_fx(
        market_db, as_of="2026-01-02"
    )
    run_batch_sweep(
        prices,
        fx_series,
        policy=load_policy(POLICY_YAML),
        rubros_path=RUBROS_YAML,
        vix_series=vix_series,
        data_caveats=caveats,
        capital_pen=1500.0,
        horizons=(90, 120),
        n_portfolios=40,
        step_days=63,
        seed=42,
        journal_db=journal_db,
        persist=True,
    )

    rc_init = sim_lab_main(
        [
            "forward-init",
            "--name",
            "cohorte_cli_test",
            "--capital-pen",
            "1500",
            "--start-date",
            "2026-01-02",
            "--market-db",
            str(market_db),
            "--journal-db",
            str(journal_db),
            "--format",
            "markdown",
        ]
    )
    assert rc_init == 0
    assert get_forward_cohort(journal_db, "cohorte_cli_test") is not None

    monkeypatch.setenv("LLM_PROVIDER", "hybrid")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:3b")
    monkeypatch.setenv("LLM_MODEL", "gemini-3.8-flash")
    monkeypatch.setenv("MONTHLY_TOKEN_BUDGET", "5000")

    local_client = _FakeOllamaClient(
        text=(
            "CAUSA_PRINCIPAL: fx\n"
            "EVIDENCIA_FECHADA:\n"
            "- Corte 95 días evaluado con compact_summary.\n"
            "HIPOTESIS_SIN_CONFIRMAR:\n"
            "- Esperar corte 120d.\n"
        )
    )
    external_client = _FakeGeminiClient(
        text=(
            "VEREDICTO: confirmada\n"
            "CAUSA_PRINCIPAL: fx\n"
            "EVIDENCIA_FECHADA:\n"
            "- Resumen compacto de cohorte validado.\n"
            "HIPOTESIS_SIN_CONFIRMAR:\n"
            "- Validar persistencia al Día 120.\n"
        )
    )

    rc_rep = sim_lab_main(
        [
            "forward-report",
            "--cohort",
            "cohorte_cli_test",
            "--as-of",
            "2026-04-07",
            "--market-db",
            str(market_db),
            "--journal-db",
            str(journal_db),
            "--lancedb-path",
            str(lancedb_dir),
            "--compact-json",
            "--review-hybrid",
        ],
        embedder=embedder,
        local_client=local_client,
        external_client=external_client,
    )
    assert rc_rep == 0
    assert len(local_client.calls) == 1
    assert len(external_client.models.calls) == 1
    local_msg = local_client.calls[0]["messages"][1]["content"]
    assert "compact_summary" not in local_msg
    assert "cohorte_cli_test" in local_msg

    tbl = lancedb.connect(str(lancedb_dir)).open_table("documents").to_arrow().to_pylist()
    assert len({r["source"] for r in tbl}) == 1
