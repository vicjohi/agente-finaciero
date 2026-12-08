"""Pruebas unitarias offline para Simulación PEN, Post-Mortem y Memoria en RAG."""

from __future__ import annotations

import csv
import hashlib
import math
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pytest

from src.agent import llm
from src.agent.orchestrator import answer_question
from src.db.journal import get_simulation_reviews, get_simulated_portfolio
from src.db.rag import search_documents
from src.engine.simulation_lab import create_pen_simulation, evaluate_simulation
from src.jobs.sim_lab import main as sim_lab_main
from src.jobs.sync_market import sync_etf_metadata, upsert_fx_rates, upsert_prices

ROOT_DIR = Path(__file__).resolve().parent.parent
FIXTURES_DIR = ROOT_DIR / "tests" / "fixtures"
POLICY_YAML = ROOT_DIR / "config" / "politica.yaml"
POLICY_MD = ROOT_DIR / "config" / "politica_inversion.md"
PRICES_CSV = FIXTURES_DIR / "sample_market_prices.csv"


class _DeterministicHashEmbedder:
    """Embedder determinista en Python puro para pruebas RAG sin red ni torch."""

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


def _seed_market_db(market_db: Path) -> None:
    sync_etf_metadata(market_db, policy_path=POLICY_YAML)
    with PRICES_CSV.open("r", encoding="utf-8", newline="") as fh:
        upsert_prices(market_db, list(csv.DictReader(fh)))

    upsert_fx_rates(
        market_db,
        [
            {"base_currency": "PEN", "quote_currency": "USD", "date": "2026-09-01", "rate": 0.2700},
            {"base_currency": "PEN", "quote_currency": "USD", "date": "2026-09-15", "rate": 0.2680},
            {"base_currency": "PEN", "quote_currency": "USD", "date": "2026-10-12", "rate": 0.2600},
        ],
    )


def test_create_pen_simulation_y_persistencia_journal_db(tmp_path: Path) -> None:
    market_db = tmp_path / "market.db"
    journal_db = tmp_path / "journal.db"
    _seed_market_db(market_db)

    # Sin start_date: toma la primera fecha común (2026-09-01).
    sim = create_pen_simulation(
        capital_pen=1000.0,
        start_date=None,
        market_db=market_db,
        journal_db=journal_db,
        policy_path=POLICY_YAML,
        fee_pct=0.001,
    )

    assert sim.id >= 1
    assert sim.start_date == "2026-09-01"
    assert sim.capital_pen == pytest.approx(1000.0)
    assert sim.fx_rate == pytest.approx(0.2700)
    assert sim.capital_usd == pytest.approx(270.0)
    assert sim.status == "open"
    assert sim.expected_return > 0
    assert sim.expected_volatility > 0

    alloc_by_ticker = {a["ticker"]: a for a in sim.allocations}
    assert set(alloc_by_ticker.keys()) == {"VWRA", "AGGU"}
    assert alloc_by_ticker["VWRA"]["weight"] == pytest.approx(0.80)
    assert alloc_by_ticker["AGGU"]["weight"] == pytest.approx(0.20)
    # 270 * 0.80 * (1 - 0.001) / 125.40 = 1.720766...
    assert alloc_by_ticker["VWRA"]["shares"] == pytest.approx(
        (270.0 * 0.80 * 0.999) / 125.40,
        rel=1e-5,
    )

    saved = get_simulated_portfolio(journal_db, sim.id)
    assert saved is not None
    assert saved["capital_usd"] == pytest.approx(270.0)

    conn = sqlite3.connect(str(journal_db))
    try:
        mode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
    finally:
        conn.close()
    assert mode == "delete"


def test_evaluate_simulation_postmortem_e_indexacion_rag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    market_db = tmp_path / "market.db"
    journal_db = tmp_path / "journal.db"
    lancedb_dir = tmp_path / "lancedb"
    embedder = _DeterministicHashEmbedder()
    _seed_market_db(market_db)

    # Preservar registros previos en llm_usage.
    llm.record_token_usage(
        db_path=journal_db,
        model="gemini-test",
        prompt_tokens=40,
        completion_tokens=10,
        purpose="pre_sim_lab",
        timestamp=datetime(2026, 12, 5, 10, 0, tzinfo=timezone.utc),
    )

    sim = create_pen_simulation(
        capital_pen=1000.0,
        start_date="2026-09-15",
        market_db=market_db,
        journal_db=journal_db,
        policy_path=POLICY_YAML,
        fee_pct=0.001,
    )
    assert sim.start_date == "2026-09-15"
    assert sim.fx_rate == pytest.approx(0.2680)
    assert sim.capital_usd == pytest.approx(268.0)

    captured: list[dict] = []

    def fake_ask(prompt: str, **kwargs) -> str:
        captured.append({"prompt": prompt, **kwargs})
        return (
            "La cartera superó el retorno esperado porque VWRA avanzó más de 3.5% en menos "
            "de un mes y la apreciación del USD frente al PEN amplificó el resultado en soles."
        )

    monkeypatch.setattr(llm, "ask", fake_ask)

    review = evaluate_simulation(
        sim.id,
        end_date="2026-10-12",
        market_db=market_db,
        journal_db=journal_db,
        lancedb_path=lancedb_dir,
        policy_path=POLICY_YAML,
        policy_md_path=POLICY_MD,
        embedder=embedder,
    )

    assert len(captured) == 1
    assert "POSTMORTEM_DATA" in captured[0]["prompt"]
    assert review.simulation_id == sim.id
    assert review.end_date == "2026-10-12"
    assert review.actual_value_usd > sim.capital_usd
    assert review.actual_value_pen == pytest.approx(review.actual_value_usd / 0.2600, rel=1e-4)
    assert review.return_diff == pytest.approx(
        review.actual_return - review.predicted_return, abs=1e-5
    )
    assert review.fx_return_on_pen == pytest.approx((0.2680 / 0.2600) - 1.0, abs=1e-5)
    assert review.attribution["benchmark_return_usd"] == pytest.approx(
        review.actual_return, abs=2e-3
    )
    assert review.attribution["excess_vs_benchmark_usd"] is not None
    assert review.attribution["do_nothing_return_pen"] == pytest.approx(0.0)
    assert review.attribution["excess_vs_do_nothing_pen"] == pytest.approx(
        review.actual_return_pen, abs=1e-5
    )
    assert len(review.attribution["etfs"]) == 2
    assert review.rag_stats["indexed"] == 1

    # Estado actualizado y guardado en simulation_reviews.
    updated_sim = get_simulated_portfolio(journal_db, sim.id)
    assert updated_sim is not None and updated_sim["status"] == "evaluated"
    reviews = get_simulation_reviews(journal_db, simulation_id=sim.id)
    assert len(reviews) == 1
    assert "Lección Aprendida" in reviews[0]["analysis_markdown"]
    assert llm.get_monthly_token_usage(journal_db, year_month="2026-12") == 50

    # Recuperación de la lección desde LanceDB vía search_documents().
    hits = search_documents(
        "leccion aprendida simulacion VWRA impacto FX PEN USD",
        lancedb_path=lancedb_dir,
        category="leccion_aprendida",
        top_k=3,
        embedder=embedder,
    )
    assert len(hits) >= 1
    assert hits[0]["category"] == "leccion_aprendida"
    assert "Simulación #" in hits[0]["text"]

    # Y ask_agent / orchestrator también recupera la lección aprendida como contexto RAG.
    agent_resp = answer_question(
        "¿Qué aprendimos de la simulación en PEN con VWRA?",
        market_db=market_db,
        journal_db=journal_db,
        lancedb_path=lancedb_dir,
        policy_path=POLICY_YAML,
        policy_md_path=POLICY_MD,
        embedder=embedder,
    )
    assert any(src["category"] == "leccion_aprendida" for src in agent_resp.rag_sources)


def test_cli_sim_lab_create_y_evaluate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    market_db = tmp_path / "market.db"
    journal_db = tmp_path / "journal.db"
    lancedb_dir = tmp_path / "lancedb"
    embedder = _DeterministicHashEmbedder()
    _seed_market_db(market_db)

    monkeypatch.setattr(
        llm,
        "ask",
        lambda prompt, **kwargs: "Post-mortem CLI generado sin llamadas externas.",
    )

    rc_create = sim_lab_main(
        [
            "create",
            "--capital-pen",
            "1000",
            "--market-db",
            str(market_db),
            "--journal-db",
            str(journal_db),
            "--policy",
            str(POLICY_YAML),
        ]
    )
    assert rc_create == 0

    rc_eval = sim_lab_main(
        [
            "evaluate",
            "--id",
            "1",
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
        ],
        embedder=embedder,
    )
    assert rc_eval == 0

    hits = search_documents(
        "Simulación #1 PEN USD",
        lancedb_path=lancedb_dir,
        category="leccion_aprendida",
        top_k=3,
        embedder=embedder,
    )
    assert len(hits) >= 1
