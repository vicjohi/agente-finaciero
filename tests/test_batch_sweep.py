"""Pruebas unitarias offline para el motor de barrido estratificado S/ 1,500."""

from __future__ import annotations

import hashlib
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

from src.db.journal import (
    get_batch_sweep,
    get_batch_sweep_results,
    list_batch_sweeps,
)
from src.db.schema import init_market_db
from src.engine.batch_sweep import (
    generate_stratified_portfolios,
    load_untruncated_price_and_fx,
    run_batch_sweep,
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
            "prompt_eval_count": 120,
            "eval_count": 60,
        }


class _FakeGeminiModels:
    def __init__(self, text: str) -> None:
        self.text = text
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        usage = SimpleNamespace(
            prompt_token_count=150,
            candidates_token_count=75,
            total_token_count=225,
        )
        return SimpleNamespace(text=self.text, usage_metadata=usage)


class _FakeGeminiClient:
    def __init__(self, text: str) -> None:
        self.models = _FakeGeminiModels(text=text)


def _seed_synthetic_multi_history_market_db(market_db: Path) -> None:
    """Siembra 3 años de precios con EXUS más corto (~1 año) y ETFs fuera de etf_metadata."""
    init_market_db(market_db)
    sync_etf_metadata(market_db, policy_path=POLICY_YAML)

    dates = pd.bdate_range("2023-01-02", "2025-12-31")
    long_tickers = [
        "VWRA", "IWDA", "CSPX", "EIMI", "AGGU", "IBTA", "IB01",
        "IGLN", "IUIT", "DTLA", "LQDA",
        "XLE", "COPX", "DBA", "XLV", "XLF", "ITA",
    ]
    short_ticker = "EXUS"
    short_start = pd.Timestamp("2025-01-02")

    rng = np.random.default_rng(123)
    price_rows: list[dict[str, Any]] = []
    fx_rows: list[dict[str, Any]] = []

    levels = {t: 50.0 + idx * 5.0 for idx, t in enumerate(long_tickers)}
    levels[short_ticker] = 40.0
    fx = 0.2700

    for i, dt in enumerate(dates):
        dt_str = dt.strftime("%Y-%m-%d")
        if i > 0:
            fx *= 1.0 + float(rng.normal(-0.0001, 0.002))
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
                drift = 0.00015 if t == "IB01" else 0.00035
                vol = 0.0005 if t == "IB01" else 0.011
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
            levels[short_ticker] *= max(0.5, 1.0 + float(rng.normal(0.0003, 0.01)))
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


def test_load_untruncated_no_recorta_historia_por_ticker_corto_y_reporta_caveats(
    tmp_path: Path,
) -> None:
    market_db = tmp_path / "market.db"
    _seed_synthetic_multi_history_market_db(market_db)

    prices, fx_series, vix_series, caveats = load_untruncated_price_and_fx(market_db)
    assert prices.index.min().strftime("%Y-%m-%d") == "2023-01-02"
    assert prices["VWRA"].notna().all()
    assert prices["EXUS"].isna().sum() > 200
    assert "EXUS" in caveats["short_history_tickers"]
    assert caveats["vix_available"] is False
    assert caveats["vix_fallback"] == "realized_vol_20d_proxy"
    assert caveats["event_catalysts_count"] == 0
    assert {"XLE", "COPX", "DBA"}.issubset(set(caveats["missing_metadata_tickers"]))
    assert vix_series is None
    assert len(fx_series) == len(prices)


def test_friccion_en_1500_pen_y_policy_compliant_determinista(tmp_path: Path) -> None:
    market_db = tmp_path / "market.db"
    journal_db = tmp_path / "journal.db"
    _seed_synthetic_multi_history_market_db(market_db)
    prices, fx_series, vix_series, caveats = load_untruncated_price_and_fx(market_db)
    policy = load_policy(POLICY_YAML)

    report = run_batch_sweep(
        prices,
        fx_series,
        policy=policy,
        rubros_path=RUBROS_YAML,
        vix_series=vix_series,
        data_caveats=caveats,
        capital_pen=1500.0,
        horizons=(90, 120),
        n_portfolios=40,
        step_days=63,
        fx_spread_pct=0.0035,
        fee_pct=0.001,
        min_fee_usd=1.0,
        slippage_pct=0.0005,
        seed=42,
        journal_db=journal_db,
        persist=True,
    )

    h90 = [r for r in report.results if r.horizon_days == 90]
    assert len(h90) >= 30

    # Carteras sin EXUS deben tener significativamente más ventanas que una con EXUS si alguna usó EXUS.
    bench = next(r for r in h90 if r.portfolio_id == "BASE_BENCH_80_20")
    assert bench.n_windows >= 10

    # Fricción en S/ 1,500: n_etfs altos / rebalanceo frecuente cuesta más que 1-2 ETFs buy-and-hold.
    f_etfs = report.summary["friction_by_n_etfs"]["90"]
    min_k = str(min(int(k) for k in f_etfs))
    max_k = str(max(int(k) for k in f_etfs))
    assert f_etfs[max_k]["median_total_cost_pct"] > f_etfs[min_k]["median_total_cost_pct"]

    f_reb = report.summary["friction_by_rebalance"]["90"]
    assert f_reb["30"]["median_total_cost_pct"] > f_reb["0"]["median_total_cost_pct"]

    # Validación estricta de policy_compliant contra politica.yaml.
    specs = generate_stratified_portfolios(
        list(prices.columns), policy, n_portfolios=40, seed=42
    )
    spec_map = {s.portfolio_id: s for s in specs}
    for row in h90:
        if row.family == "nucleo_satelite_ips":
            assert row.policy_compliant is True
        if row.family == "exploratoria_lab" and any(
            t in {"XLE", "COPX", "DBA", "XLV", "XLF", "ITA"} for t in row.weights
        ):
            assert row.policy_compliant is False
        assert row.portfolio_id in spec_map

    # Verificar persistencia SQLite y journal_mode=DELETE.
    assert report.sweep_id is not None
    saved = get_batch_sweep(journal_db, report.sweep_id)
    assert saved is not None
    assert saved["n_portfolios"] == 40
    assert len(list_batch_sweeps(journal_db)) == 1
    ips_rows = get_batch_sweep_results(
        journal_db, report.sweep_id, horizon_days=90, policy_compliant=True
    )
    assert len(ips_rows) >= 5

    conn = sqlite3.connect(str(journal_db))
    try:
        mode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
    finally:
        conn.close()
    assert mode == "delete"
    assert not Path(f"{journal_db}-wal").exists()
    assert not Path(f"{journal_db}-shm").exists()


def test_cli_batch_sweep_con_review_hybrid_indexa_solo_un_resumen_en_rag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    market_db = tmp_path / "market.db"
    journal_db = tmp_path / "journal.db"
    lancedb_dir = tmp_path / "lancedb"
    embedder = _DeterministicHashEmbedder()
    _seed_synthetic_multi_history_market_db(market_db)

    monkeypatch.setenv("LLM_PROVIDER", "hybrid")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:3b")
    monkeypatch.setenv("LLM_MODEL", "gemini-3.8-flash")
    monkeypatch.setenv("MONTHLY_TOKEN_BUDGET", "5000")

    local_client = _FakeOllamaClient(
        text=(
            "CAUSA_PRINCIPAL: sectorial\n"
            "EVIDENCIA_FECHADA:\n"
            "- Barrido S/ 1,500 muestra mayor costo relativo en carteras con 8 ETFs.\n"
            "HIPOTESIS_SIN_CONFIRMAR:\n"
            "- Validar en forward-test de 120 días.\n"
        )
    )
    external_client = _FakeGeminiClient(
        text=(
            "VEREDICTO: confirmada\n"
            "CAUSA_PRINCIPAL: sectorial\n"
            "EVIDENCIA_FECHADA:\n"
            "- Fricción de comisión mínima USD 1.00 penaliza fragmentación excesiva en S/ 1,500.\n"
            "HIPOTESIS_SIN_CONFIRMAR:\n"
            "- Confirmar persistencia out-of-sample en 90/120 días.\n"
        )
    )

    rc = sim_lab_main(
        [
            "batch-sweep",
            "--capital-pen",
            "1500",
            "--horizons",
            "90,120",
            "--n-portfolios",
            "24",
            "--step-days",
            "90",
            "--market-db",
            str(market_db),
            "--journal-db",
            str(journal_db),
            "--lancedb-path",
            str(lancedb_dir),
            "--policy",
            str(POLICY_YAML),
            "--rubros",
            str(RUBROS_YAML),
            "--format",
            "json",
            "--review-hybrid",
        ],
        embedder=embedder,
        local_client=local_client,
        external_client=external_client,
    )
    assert rc == 0
    assert len(local_client.calls) == 1
    assert len(external_client.models.calls) == 1

    # Verificar que LanceDB recibió 1 documento destilado (no 24 carteras individuales).
    tbl = lancedb.connect(str(lancedb_dir)).open_table("documents").to_arrow().to_pylist()
    sources = {r["source"] for r in tbl}
    assert len(sources) == 1
    assert all(s.startswith("hybrid_review:") for s in sources)
