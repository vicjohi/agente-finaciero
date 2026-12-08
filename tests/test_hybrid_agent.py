"""Pruebas unitarias offline para soporte híbrido Ollama (local) + Gemini (externo) + RAG."""

from __future__ import annotations

import csv
import hashlib
import math
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.agent import llm
from src.agent.hybrid_review import review_hypothesis
from src.agent.orchestrator import answer_question
from src.db.journal import get_hypothesis_reviews
from src.db.rag import search_documents
from src.engine.simulation_lab import create_pen_simulation
from src.jobs.review_hypothesis import main as review_hypothesis_main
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


class _FakeOllamaClient:
    def __init__(
        self,
        text: str = "Hipótesis local de prueba",
        prompt_tokens: int = 90,
        completion_tokens: int = 40,
    ) -> None:
        self.text = text
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.calls: list[dict] = []

    def chat(self, *, model: str, messages: list[dict[str, str]]) -> dict:
        self.calls.append({"model": model, "messages": messages})
        return {
            "message": {"role": "assistant", "content": self.text},
            "prompt_eval_count": self.prompt_tokens,
            "eval_count": self.completion_tokens,
        }


class _FakeGeminiModels:
    def __init__(
        self,
        text: str = "VEREDICTO: refinada\nRevisión externa completa.",
        prompt_tokens: int = 110,
        completion_tokens: int = 55,
    ) -> None:
        self.text = text
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.calls: list[dict] = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        usage = SimpleNamespace(
            prompt_token_count=self.prompt_tokens,
            candidates_token_count=self.completion_tokens,
            total_token_count=self.prompt_tokens + self.completion_tokens,
        )
        return SimpleNamespace(text=self.text, usage_metadata=usage)


class _FakeGeminiClient:
    def __init__(
        self,
        text: str = "VEREDICTO: refinada\nRevisión externa completa.",
        prompt_tokens: int = 110,
        completion_tokens: int = 55,
    ) -> None:
        self.models = _FakeGeminiModels(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )


def _seed_market_db(market_db: Path) -> None:
    sync_etf_metadata(market_db, policy_path=POLICY_YAML)
    with PRICES_CSV.open("r", encoding="utf-8", newline="") as fh:
        upsert_prices(market_db, list(csv.DictReader(fh)))
    upsert_fx_rates(
        market_db,
        [
            {"base_currency": "PEN", "quote_currency": "USD", "date": "2026-09-01", "rate": 0.2700},
            {"base_currency": "PEN", "quote_currency": "USD", "date": "2026-10-12", "rate": 0.2600},
        ],
    )


def test_ollama_registra_tokens_sin_consumir_ni_bloquearse_por_presupuesto_externo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    journal_db = tmp_path / "journal.db"
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:7b")
    monkeypatch.setenv("OLLAMA_MODEL_LIGHT", "qwen2.5:3b")
    fixed_now = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)

    # Agotar completamente el presupuesto externo (100 / 100).
    llm.record_token_usage(
        db_path=journal_db,
        model="gemini-3.8-flash",
        prompt_tokens=70,
        completion_tokens=30,
        purpose="external_exhausted",
        timestamp=fixed_now,
    )
    assert llm.get_monthly_token_usage(journal_db, year_month="2026-12") == 100

    ollama_client = _FakeOllamaClient(
        text="Análisis local sin costo externo.",
        prompt_tokens=80,
        completion_tokens=45,
    )
    reply = llm.ask(
        "Analiza el impacto climático en agricultura",
        system_prompt="Regla: Python calcula.",
        light=True,
        purpose="local_climate_scan",
        db_path=journal_db,
        budget=100,
        client=ollama_client,
        now=fixed_now,
    )

    assert reply == "Análisis local sin costo externo."
    assert len(ollama_client.calls) == 1
    assert ollama_client.calls[0]["model"] == "qwen2.5:3b"
    assert ollama_client.calls[0]["messages"] == [
        {"role": "system", "content": "Regla: Python calcula."},
        {"role": "user", "content": "Analiza el impacto climático en agricultura"},
    ]

    # El presupuesto externo sigue en 100, pero el total combinado incluye los 125 tokens locales.
    assert llm.get_monthly_token_usage(journal_db, year_month="2026-12") == 100
    assert (
        llm.get_monthly_token_usage(
            journal_db,
            year_month="2026-12",
            include_local=True,
        )
        == 225
    )

    conn = sqlite3.connect(str(journal_db))
    try:
        rows = conn.execute(
            "SELECT model, total_tokens, purpose FROM llm_usage ORDER BY id ASC"
        ).fetchall()
    finally:
        conn.close()

    assert rows == [
        ("gemini-3.8-flash", 100, "external_exhausted"),
        ("ollama:qwen2.5:3b", 125, "local_climate_scan"),
    ]


def test_ollama_http_transport_sin_cliente_inyectado(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    journal_db = tmp_path / "journal.db"
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ollama:11434")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:7b")
    monkeypatch.setenv("OLLAMA_TIMEOUT_SECONDS", "45")

    captured: list[dict] = []

    def fake_post(url: str, payload: dict, timeout: float) -> dict:
        captured.append({"url": url, "payload": payload, "timeout": timeout})
        return {
            "message": {"role": "assistant", "content": "Respuesta HTTP Ollama"},
            "prompt_eval_count": 30,
            "eval_count": 20,
        }

    monkeypatch.setattr(llm, "_ollama_http_post", fake_post)
    fixed_now = datetime(2026, 12, 8, 12, 10, tzinfo=timezone.utc)

    reply = llm.ask(
        "Resume riesgo cambiario",
        system_prompt="Solo cifras exactas.",
        purpose="http_transport_test",
        db_path=journal_db,
        now=fixed_now,
    )

    assert reply == "Respuesta HTTP Ollama"
    assert len(captured) == 1
    assert captured[0]["url"] == "http://ollama:11434/api/chat"
    assert captured[0]["timeout"] == pytest.approx(45.0)
    assert captured[0]["payload"] == {
        "model": "qwen2.5:7b",
        "messages": [
            {"role": "system", "content": "Solo cifras exactas."},
            {"role": "user", "content": "Resume riesgo cambiario"},
        ],
        "stream": False,
    }


def test_modo_hybrid_enruta_default_a_ollama_y_explicito_a_gemini(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    journal_db = tmp_path / "journal.db"
    monkeypatch.setenv("LLM_PROVIDER", "hybrid")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:7b")
    monkeypatch.setenv("LLM_MODEL", "gemini-3.8-flash")
    monkeypatch.setenv("MONTHLY_TOKEN_BUDGET", "150")
    fixed_now = datetime(2026, 12, 8, 12, 20, tzinfo=timezone.utc)

    local_client = _FakeOllamaClient(text="Borrador local", prompt_tokens=200, completion_tokens=100)
    external_client = _FakeGeminiClient(text="Crítica externa", prompt_tokens=100, completion_tokens=60)

    # Por defecto en hybrid usa Ollama (no gasta presupuesto externo aunque consuma 300 tokens locales).
    res_local = llm.ask(
        "Genera hipótesis",
        db_path=journal_db,
        client=local_client,
        now=fixed_now,
    )
    assert res_local == "Borrador local"
    assert llm.get_monthly_token_usage(journal_db, year_month="2026-12") == 0

    # Llamada explícita a Gemini usa presupuesto externo (160 >= 150) y bloquea una segunda externa.
    res_ext = llm.ask(
        "Critica hipótesis",
        provider="gemini",
        db_path=journal_db,
        client=external_client,
        now=fixed_now,
    )
    assert res_ext == "Crítica externa"
    assert llm.get_monthly_token_usage(journal_db, year_month="2026-12") == 160

    with pytest.raises(llm.TokenBudgetExceededError):
        llm.ask(
            "Segunda crítica bloqueada",
            provider="gemini",
            db_path=journal_db,
            client=external_client,
            now=fixed_now,
        )


def test_review_hypothesis_hibrido_persiste_y_retroalimenta_rag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    market_db = tmp_path / "market.db"
    journal_db = tmp_path / "journal.db"
    lancedb_dir = tmp_path / "lancedb"
    embedder = _DeterministicHashEmbedder()
    _seed_market_db(market_db)

    sim = create_pen_simulation(
        capital_pen=1000.0,
        start_date="2026-09-01",
        market_db=market_db,
        journal_db=journal_db,
        policy_path=POLICY_YAML,
    )

    monkeypatch.setenv("LLM_PROVIDER", "hybrid")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:7b")
    monkeypatch.setenv("LLM_MODEL", "gemini-3.8-flash")
    monkeypatch.setenv("MONTHLY_TOKEN_BUDGET", "5000")

    local_client = _FakeOllamaClient(
        text=(
            "Tesis: el bloque núcleo con VWRA captura crecimiento global pero queda expuesto "
            "a volatilidad cambiaria PEN/USD.\nDuda 1: ¿El shock es macro o político?"
        ),
        prompt_tokens=150,
        completion_tokens=70,
    )
    external_client = _FakeGeminiClient(
        text=(
            "VEREDICTO: refinada\n"
            "Puntos ciegos: no basta evaluar 1 mes; validar impacto de tasas Fed y shock político local.\n"
            "Regla: exigir al menos 2 regímenes out-of-sample antes de sobreponderar satélites."
        ),
        prompt_tokens=120,
        completion_tokens=60,
    )

    res = review_hypothesis(
        "Sensibilidad de cartera global PEN/USD ante shocks políticos y de tasas",
        sector="renta_variable_global",
        simulation_id=sim.id,
        deterministic_data={"cagr": 0.11, "max_drawdown": -0.08},
        journal_db=journal_db,
        lancedb_path=lancedb_dir,
        policy_md_path=POLICY_MD,
        embedder=embedder,
        local_client=local_client,
        external_client=external_client,
    )

    assert res.review_id >= 1
    assert res.local_model == "ollama:qwen2.5:7b"
    assert res.external_model == "gemini-3.8-flash"
    assert res.external_status == "reviewed"
    assert res.verdict == "refinada"
    assert res.rag_stats["indexed"] == 1
    assert len(local_client.calls) == 1
    assert len(external_client.models.calls) == 1
    assert "DETERMINISTIC_DATA" in external_client.models.calls[0]["contents"]
    assert "<hipotesis_local>" in external_client.models.calls[0]["contents"]

    rows = get_hypothesis_reviews(journal_db, sector="renta_variable_global")
    assert len(rows) == 1
    assert rows[0]["verdict"] == "refinada"
    assert rows[0]["simulation_id"] == sim.id

    conn = sqlite3.connect(str(journal_db))
    try:
        mode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
    finally:
        conn.close()
    assert mode == "delete"

    # La hipótesis revisada queda indexada en LanceDB y es recuperable por orchestrator.
    hits = search_documents(
        "shock político tasas Fed sensibilidad PEN USD out-of-sample",
        lancedb_path=lancedb_dir,
        category="hipotesis_revisada",
        top_k=3,
        embedder=embedder,
    )
    assert len(hits) >= 1
    assert hits[0]["category"] == "hipotesis_revisada"

    agent_resp = answer_question(
        "¿Qué aprendimos sobre shocks políticos y tasas Fed en PEN/USD?",
        market_db=market_db,
        journal_db=journal_db,
        lancedb_path=lancedb_dir,
        policy_path=POLICY_YAML,
        policy_md_path=POLICY_MD,
        embedder=embedder,
        llm_client=_FakeOllamaClient(text="Respuesta enriquecida por RAG híbrido."),
    )
    assert any(src["category"] == "hipotesis_revisada" for src in agent_resp.rag_sources)


def test_review_hypothesis_degrada_a_solo_local_si_presupuesto_agotado(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    journal_db = tmp_path / "journal.db"
    lancedb_dir = tmp_path / "lancedb"
    embedder = _DeterministicHashEmbedder()

    monkeypatch.setenv("LLM_PROVIDER", "hybrid")
    monkeypatch.setenv("MONTHLY_TOKEN_BUDGET", "50")
    llm.record_token_usage(
        db_path=journal_db,
        model="gemini-3.8-flash",
        prompt_tokens=30,
        completion_tokens=20,
        purpose="agotar_presupuesto",
    )

    local_client = _FakeOllamaClient(text="Hipótesis local por resiliencia.")
    external_client = _FakeGeminiClient(text="No debería llamarse")

    res = review_hypothesis(
        "Impacto de El Niño en agroindustria",
        sector="agro",
        journal_db=journal_db,
        lancedb_path=lancedb_dir,
        policy_md_path=POLICY_MD,
        embedder=embedder,
        local_client=local_client,
        external_client=external_client,
    )

    assert res.external_status == "budget_exceeded"
    assert res.verdict == "solo_local"
    assert res.external_model == ""
    assert len(local_client.calls) == 1
    assert len(external_client.models.calls) == 0

    hits = search_documents(
        "El Niño agroindustria",
        lancedb_path=lancedb_dir,
        category="hipotesis_local",
        top_k=3,
        embedder=embedder,
    )
    assert len(hits) >= 1


def test_cli_review_hypothesis_local_only_y_hibrido(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    journal_db = tmp_path / "journal.db"
    lancedb_dir = tmp_path / "lancedb"
    embedder = _DeterministicHashEmbedder()
    monkeypatch.setenv("LLM_PROVIDER", "hybrid")

    local_client = _FakeOllamaClient(text="Hipótesis CLI local.")
    external_client = _FakeGeminiClient(text="VEREDICTO: confirmada\nValidada.")

    rc_local = review_hypothesis_main(
        [
            "Cobre ante transición energética",
            "--sector",
            "mineria",
            "--local-only",
            "--light-local",
            "--journal-db",
            str(journal_db),
            "--lancedb-path",
            str(lancedb_dir),
            "--policy-md",
            str(POLICY_MD),
        ],
        embedder=embedder,
        local_client=local_client,
        external_client=external_client,
    )
    assert rc_local == 0
    assert len(local_client.calls) == 1
    assert len(external_client.models.calls) == 0

    rc_hybrid = review_hypothesis_main(
        [
            "Cobre ante transición energética",
            "--sector",
            "mineria",
            "--light-external",
            "--journal-db",
            str(journal_db),
            "--lancedb-path",
            str(lancedb_dir),
            "--policy-md",
            str(POLICY_MD),
        ],
        embedder=embedder,
        local_client=local_client,
        external_client=external_client,
    )
    assert rc_hybrid == 0
    assert len(local_client.calls) == 2
    assert len(external_client.models.calls) == 1

    reviews = get_hypothesis_reviews(journal_db, sector="mineria")
    assert len(reviews) == 2
    assert reviews[0]["verdict"] == "confirmada"
    assert reviews[1]["verdict"] == "solo_local"
