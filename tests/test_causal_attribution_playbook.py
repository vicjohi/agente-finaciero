"""Pruebas unitarias offline para atribución causal (Capa 1 + RAG point-in-time + Playbook)."""

from __future__ import annotations

import hashlib
import math
import re
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import lancedb
import pandas as pd
import pytest

from src.agent import llm
from src.agent.hybrid_review import (
    explain_sector_performance,
    review_hypothesis,
    update_sector_playbook,
)
from src.db.journal import (
    get_hypothesis_reviews,
    get_sector_playbook,
    list_sector_playbooks,
)
from src.db.rag import index_text_document, search_documents
from src.db.schema import init_market_db
from src.engine.simulation_lab import compute_sector_factor_attribution_from_db
from src.jobs.review_hypothesis import main as review_hypothesis_main
from src.jobs.sync_exogenous import (
    upsert_crowd_sentiment_sqlite,
    upsert_event_catalysts_sqlite,
    upsert_exogenous_series_sqlite,
)
from src.jobs.sync_market import upsert_fx_rates, upsert_prices

ROOT_DIR = Path(__file__).resolve().parent.parent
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
            prompt_token_count=140,
            candidates_token_count=70,
            total_token_count=210,
        )
        return SimpleNamespace(text=self.text, usage_metadata=usage)


class _FakeGeminiClient:
    def __init__(self, text: str) -> None:
        self.models = _FakeGeminiModels(text=text)


def _seed_causal_market_db(market_db: Path) -> None:
    init_market_db(market_db)
    dates = pd.bdate_range("2026-09-01", periods=35)
    date_strs = [d.strftime("%Y-%m-%d") for d in dates]

    oil_rets = [0.015 if i % 2 == 0 else -0.006 for i in range(35)]
    vix_diffs = [0.8 if i % 2 == 0 else -0.4 for i in range(35)]

    px_xle = 80.0
    px_vwra = 100.0
    px_dba = 25.0
    px_oil = 68.0
    vix = 16.0
    fx_pen_usd = 0.2700

    price_rows: list[dict[str, Any]] = []
    fx_rows: list[dict[str, Any]] = []
    exo_rows: list[dict[str, Any]] = []
    sent_rows: list[dict[str, Any]] = []

    for i, dt_str in enumerate(date_strs):
        if i > 0:
            px_xle *= 1.0 + oil_rets[i]
            px_oil *= 1.0 + oil_rets[i]
            px_vwra *= 1.0 - 0.005 * vix_diffs[i]
            px_dba *= 1.0 - (0.008 if i < 25 else -0.002)
            vix += vix_diffs[i]
            fx_pen_usd *= 0.9992  # PEN se deprecia levemente frente a USD -> retorno PEN > USD

        for ticker, px in (("XLE", px_xle), ("VWRA", px_vwra), ("DBA", px_dba)):
            price_rows.append(
                {
                    "ticker": ticker,
                    "date": dt_str,
                    "close": round(px, 6),
                    "adj_close": round(px, 6),
                    "volume": 1200.0,
                    "currency": "USD",
                    "source": "synthetic",
                }
            )

        fx_rows.append(
            {
                "base_currency": "PEN",
                "quote_currency": "USD",
                "date": dt_str,
                "rate": round(fx_pen_usd, 6),
                "source": "synthetic",
            }
        )
        exo_rows.extend(
            [
                {
                    "series_id": "DCOILWTICO",
                    "date": dt_str,
                    "domain": "commodity",
                    "value": round(px_oil, 6),
                    "unit": "USD/bbl",
                    "source": "fred",
                },
                {
                    "series_id": "VIXCLS",
                    "date": dt_str,
                    "domain": "volatilidad",
                    "value": round(vix, 6),
                    "unit": "index",
                    "source": "fred",
                },
                {
                    "series_id": "FEDFUNDS",
                    "date": dt_str,
                    "domain": "macro",
                    "value": 4.50,  # varianza cero
                    "unit": "pct",
                    "source": "fred",
                },
            ]
        )
        sent_rows.append(
            {
                "date": dt_str,
                "sector": "energia",
                "ticker": "_SECTOR_",
                "metric_name": "breadth",
                "score": round(0.1 + 0.015 * i, 4),
                "raw_value": 0.6,
                "sample_size": 3,
                "source": "local_prices",
            }
        )

    exo_rows.extend(
        [
            {
                "series_id": "ONI_ENSO",
                "date": "2026-09-01",
                "domain": "clima",
                "value": 0.65,
                "unit": "degC_anomaly",
                "source": "noaa_cpc",
            },
            {
                "series_id": "ONI_ENSO",
                "date": "2026-10-01",
                "domain": "clima",
                "value": 1.15,
                "unit": "degC_anomaly",
                "source": "noaa_cpc",
            },
            # Dato futuro posterior a end_date=2026-10-12 que NO debe filtrarse.
            {
                "series_id": "ONI_ENSO",
                "date": "2026-10-25",
                "domain": "clima",
                "value": 2.90,
                "unit": "degC_anomaly",
                "source": "noaa_cpc",
            },
        ]
    )

    upsert_prices(market_db, price_rows)
    upsert_fx_rates(market_db, fx_rows)
    upsert_exogenous_series_sqlite(market_db, exo_rows)
    upsert_crowd_sentiment_sqlite(market_db, sent_rows)
    upsert_event_catalysts_sqlite(
        market_db,
        [
            {
                "event_id": "ev-enso-agro-oct",
                "date": "2026-10-05",
                "domain": "climatico",
                "region": "LATAM",
                "sectors": ["agro_alimentos"],
                "severity": 0.85,
                "sentiment_score": -0.65,
                "summary": "Sequía e impacto El Niño moderado en cosechas regionales.",
                "source": "noaa_cpc",
            },
            {
                "event_id": "ev-future-should-not-leak",
                "date": "2026-10-25",
                "domain": "politico",
                "region": "GLOBAL",
                "sectors": ["agro_alimentos", "energia"],
                "severity": 0.95,
                "sentiment_score": -0.9,
                "summary": "EVENTO_FUTURO_PROHIBIDO posterior al corte.",
                "source": "future_feed",
            },
        ],
    )


def test_capa1_atribucion_determinista_macro_fx_enso_masas(tmp_path: Path) -> None:
    market_db = tmp_path / "market.db"
    _seed_causal_market_db(market_db)

    attr = compute_sector_factor_attribution_from_db(
        market_db,
        start_date="2026-09-01",
        end_date="2026-10-12",
        rubros_path=RUBROS_YAML,
    )
    assert attr["start_date"] == "2026-09-01"
    assert attr["end_date"] == "2026-10-12"

    # ONI_ENSO futuro (2026-10-25 = 2.90) no debe contaminar el corte 2026-10-12.
    assert attr["factor_moves"]["ONI_ENSO"]["end_value"] == pytest.approx(1.15)
    assert attr["factor_moves"]["ONI_ENSO"]["enso_regime"] == "el_nino"
    assert attr["fx_pen_usd"]["fx_return_on_pen"] > 0

    energia = attr["sectors"]["energia"]
    assert energia["return_pen"] > energia["return_usd"]
    assert energia["fx_contribution_pen"] > 0
    assert energia["factor_sensitivities"]["DCOILWTICO"]["corr"] == pytest.approx(1.0, abs=1e-5)
    assert energia["factor_sensitivities"]["DCOILWTICO"]["beta"] == pytest.approx(1.0, abs=1e-5)
    assert energia["factor_sensitivities"]["FEDFUNDS"]["corr"] is None
    assert energia["factor_sensitivities"]["FEDFUNDS"]["reason"] == "varianza_cero"
    assert energia["sentiment_delta"] > 0

    rv_global = attr["sectors"]["renta_variable_global"]
    assert rv_global["factor_sensitivities"]["VIXCLS"]["corr"] == pytest.approx(-1.0, abs=1e-5)

    agro = attr["sectors"]["agro_alimentos"]
    assert [ev["event_id"] for ev in agro["dated_events"]] == ["ev-enso-agro-oct"]
    assert attr["ranking_best_to_worst"][0]["sector"] == "energia"
    assert attr["ranking_best_to_worst"][-1]["sector"] == "agro_alimentos"


def test_capa2_rag_point_in_time_clasificacion_causal_y_playbook(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    market_db = tmp_path / "market.db"
    journal_db = tmp_path / "journal.db"
    lancedb_dir = tmp_path / "lancedb"
    embedder = _DeterministicHashEmbedder()
    _seed_causal_market_db(market_db)

    # Indexar 1 documento pasado válido y 1 documento futuro (> 2026-10-12).
    index_text_document(
        "Reporte NOAA de septiembre-octubre confirma anomalía El Niño +1.15C afectando agroindustria.",
        source="doc:agro_pasado",
        filename="noaa_agro_oct.md",
        category="climatico",
        doc_date="2026-10-08",
        lancedb_path=lancedb_dir,
        embedder=embedder,
    )
    index_text_document(
        "SECRETO_FUTURO_2026_10_25 evento posterior al corte sobre agroindustria.",
        source="doc:agro_futuro",
        filename="futuro_agro.md",
        category="climatico",
        doc_date="2026-10-25",
        lancedb_path=lancedb_dir,
        embedder=embedder,
    )

    # Verificar filtro point-in-time directo en search_documents.
    pit_hits = search_documents(
        "agroindustria El Niño",
        lancedb_path=lancedb_dir,
        max_doc_date="2026-10-12",
        top_k=5,
        embedder=embedder,
    )
    assert len(pit_hits) == 1
    assert pit_hits[0]["doc_date"] == "2026-10-08"
    assert all("SECRETO_FUTURO" not in h["text"] for h in pit_hits)

    monkeypatch.setenv("LLM_PROVIDER", "hybrid")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:7b")
    monkeypatch.setenv("LLM_MODEL", "gemini-3.8-flash")
    monkeypatch.setenv("MONTHLY_TOKEN_BUDGET", "5000")

    local_client = _FakeOllamaClient(
        text=(
            "CAUSA_PRINCIPAL: climatico\n"
            "CAUSAS_SECUNDARIAS: fx, macro\n"
            "EVIDENCIA_FECHADA:\n"
            "- Anomalía ONI_ENSO de +1.15C y evento 2026-10-05 explican caída de agro_alimentos.\n"
            "HIPOTESIS_SIN_CONFIRMAR:\n"
            "- Posible impacto adicional de fletes marítimos aún sin serie local.\n"
        )
    )
    external_client = _FakeGeminiClient(
        text=(
            "VEREDICTO: confirmada\n"
            "CAUSA_PRINCIPAL: climatico\n"
            "CAUSAS_SECUNDARIAS: fx\n"
            "EVIDENCIA_FECHADA:\n"
            "- Boletín NOAA 2026-10-08 y evento 2026-10-05 respaldan choque climático en agro_alimentos.\n"
            "HIPOTESIS_SIN_CONFIRMAR:\n"
            "- Falta validar persistencia de márgenes en empresas procesadoras.\n"
        )
    )

    res = explain_sector_performance(
        "agro_alimentos",
        start_date="2026-09-01",
        end_date="2026-10-12",
        market_db=market_db,
        rubros_path=RUBROS_YAML,
        journal_db=journal_db,
        lancedb_path=lancedb_dir,
        embedder=embedder,
        local_client=local_client,
        external_client=external_client,
    )

    assert res.external_status == "reviewed"
    assert res.verdict == "confirmada"
    assert res.causal_classification["primary_cause"] == "climatico"
    assert res.causal_classification["secondary_causes"] == ["fx"]
    assert res.causal_classification["evidence_status"] == "respaldada_con_evidencia_fechada"
    assert res.causal_classification["dated_evidence_count"] >= 2

    # Confirmar que ni Ollama ni Gemini recibieron documentos ni eventos posteriores a 2026-10-12.
    local_user_msg = local_client.calls[0]["messages"][1]["content"]
    ext_prompt = external_client.models.calls[0]["contents"]
    assert "SECRETO_FUTURO_2026_10_25" not in local_user_msg
    assert "EVENTO_FUTURO_PROHIBIDO" not in local_user_msg
    assert "SECRETO_FUTURO_2026_10_25" not in ext_prompt
    assert "EVENTO_FUTURO_PROHIBIDO" not in ext_prompt
    assert "ev-enso-agro-oct" in local_user_msg

    # Playbook creado en journal.db + indexado en LanceDB (playbook_rubro).
    pb = get_sector_playbook(journal_db, "agro_alimentos")
    assert pb is not None
    assert pb["review_count"] == 1
    assert pb["confirmed_count"] == 1
    assert pb["dominant_causes"] == {"climatico": 1}
    assert len(pb["dated_evidence_rules"]) >= 1
    assert len(pb["unconfirmed_hypotheses"]) >= 1

    # Segunda revisión (con CLI y solo local al agotar presupuesto): actualiza Playbook idempotentemente sin duplicar chunks.
    monkeypatch.setenv("MONTHLY_TOKEN_BUDGET", "210")  # ya se consumieron 210 tokens de Gemini
    rc = review_hypothesis_main(
        [
            "Segunda revisión agro",
            "--sector",
            "agro_alimentos",
            "--start-date",
            "2026-09-01",
            "--end-date",
            "2026-10-12",
            "--market-db",
            str(market_db),
            "--rubros",
            str(RUBROS_YAML),
            "--journal-db",
            str(journal_db),
            "--lancedb-path",
            str(lancedb_dir),
            "--update-playbook",
        ],
        embedder=embedder,
        local_client=local_client,
        external_client=external_client,
    )
    assert rc == 0
    assert len(external_client.models.calls) == 1  # degradó a solo_local sin llamar a Gemini

    pb2 = get_sector_playbook(journal_db, "agro_alimentos")
    assert pb2 is not None
    assert pb2["review_count"] == 2
    assert len(list_sector_playbooks(journal_db)) == 1

    pb_hits = search_documents(
        "Playbook agro_alimentos climático",
        lancedb_path=lancedb_dir,
        category="playbook_rubro",
        top_k=5,
        embedder=embedder,
    )
    assert len(pb_hits) == 1

    # Verificar que no se duplicó la entrada del playbook en LanceDB.
    tbl = lancedb.connect(str(lancedb_dir)).open_table("documents").to_arrow().to_pylist()
    pb_rows = [r for r in tbl if r["source"] == "sector_playbook:agro_alimentos"]
    assert len(pb_rows) == 1

    # Guardrail determinista: si no hay fuentes ni eventos fechados, nunca marca evidencia fechada confirmada.
    unconfirmed = review_hypothesis(
        "Rumor sectorial sin fuente",
        sector="salud",
        as_of_date="2026-10-12",
        consult_external=False,
        journal_db=journal_db,
        lancedb_path=tmp_path / "lancedb_empty",
        embedder=embedder,
        local_client=_FakeOllamaClient(
            text=(
                "CAUSA_PRINCIPAL: politico\n"
                "EVIDENCIA_FECHADA:\n"
                "- Supuesto sin respaldo real.\n"
            )
        ),
    )
    assert unconfirmed.causal_classification["primary_cause"] == "politico"
    assert unconfirmed.causal_classification["evidence_status"] == "hipotesis_sin_confirmar"
    assert unconfirmed.causal_classification["dated_evidence_count"] == 0
    assert len(unconfirmed.causal_classification["unconfirmed_hypotheses"]) == 1

    update_sector_playbook(
        "salud",
        journal_db=journal_db,
        lancedb_path=tmp_path / "lancedb_empty",
        embedder=embedder,
        as_of_date="2026-10-12",
    )

    conn = sqlite3.connect(str(journal_db))
    try:
        mode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
    finally:
        conn.close()
    assert mode == "delete"
    assert not Path(f"{journal_db}-wal").exists()
    assert not Path(f"{journal_db}-shm").exists()


def test_aislamiento_rag_por_rubro_y_guardrail_evidencia_fechada(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    market_db = tmp_path / "market.db"
    journal_db = tmp_path / "journal.db"
    lancedb_dir = tmp_path / "lancedb"
    embedder = _DeterministicHashEmbedder()
    _seed_causal_market_db(market_db)

    # Poblar LanceDB con fuentes que NO deben contaminar una revisión del rubro energia.
    index_text_document(
        "Política de Inversión Personal benchmark 80/20 VWRA AGGU.",
        source="/app/config/politica_inversion.md",
        filename="politica_inversion.md",
        category="politica",
        doc_date="2026-10-01",
        lancedb_path=lancedb_dir,
        embedder=embedder,
    )
    index_text_document(
        "Simulación #1 con capital inicial 183.000 PEN en cartera núcleo 80/20 VWRA AGGU.",
        source="simulation_review:1:2026-10-01",
        filename="leccion_simulacion_1.md",
        category="leccion_aprendida",
        doc_date="2026-10-01",
        lancedb_path=lancedb_dir,
        embedder=embedder,
    )
    index_text_document(
        "# Hipótesis Híbrida — energia\n\n- **Veredicto:** `rechazada`\n\nAlucinación previa 80/20.",
        source="hybrid_review:99",
        filename="hipotesis_99.md",
        category="hipotesis_revisada",
        doc_date="2026-10-02",
        lancedb_path=lancedb_dir,
        embedder=embedder,
    )
    index_text_document(
        "# Playbook del Rubro: agro_alimentos\n\nReglas exclusivas de agro_alimentos.",
        source="sector_playbook:agro_alimentos",
        filename="playbook_agro_alimentos.md",
        category="playbook_rubro",
        doc_date="2026-10-03",
        lancedb_path=lancedb_dir,
        embedder=embedder,
    )
    index_text_document(
        "Boletín sobre sequía en cosechas de maíz y agroindustria regional.",
        source="doc:agro_externo",
        filename="boletin_agro.md",
        category="climatico",
        doc_date="2026-10-04",
        lancedb_path=lancedb_dir,
        embedder=embedder,
    )

    monkeypatch.setenv("LLM_PROVIDER", "hybrid")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:3b")
    monkeypatch.setenv("LLM_MODEL", "gemini-3.8-flash")
    monkeypatch.setenv("MONTHLY_TOKEN_BUDGET", "5000")

    local_client = _FakeOllamaClient(
        text=(
            "CAUSA_PRINCIPAL: sectorial\n"
            "EVIDENCIA_FECHADA:\n"
            "- Sin eventos fechados en ventana para energia.\n"
            "HIPOTESIS_SIN_CONFIRMAR:\n"
            "- Sensibilidad observada con DCOILWTICO pendiente de eventos fechados.\n"
        )
    )
    external_client = _FakeGeminiClient(
        text=(
            "VEREDICTO: confirmada\n"
            "CAUSA_PRINCIPAL: sectorial\n"
            "EVIDENCIA_FECHADA:\n"
            "- Métricas deterministas de XLE.\n"
            "HIPOTESIS_SIN_CONFIRMAR:\n"
            "- Sin eventos fechados en ventana.\n"
        )
    )

    res = explain_sector_performance(
        "energia",
        start_date="2026-09-01",
        end_date="2026-10-12",
        market_db=market_db,
        rubros_path=RUBROS_YAML,
        journal_db=journal_db,
        lancedb_path=lancedb_dir,
        policy_md_path=ROOT_DIR / "config" / "politica_inversion.md",
        embedder=embedder,
        local_client=local_client,
        external_client=external_client,
    )

    assert res.rag_sources == []
    assert res.causal_classification["dated_evidence_count"] == 0
    assert res.causal_classification["evidence_status"] == "hipotesis_sin_confirmar"

    local_user_msg = local_client.calls[0]["messages"][1]["content"]
    ext_prompt = external_client.models.calls[0]["contents"]
    for prompt_txt in (local_user_msg, ext_prompt):
        assert "183.000 PEN" not in prompt_txt
        assert "leccion_simulacion_1.md" not in prompt_txt
        assert "politica_inversion.md" not in prompt_txt
        assert "Alucinación previa 80/20" not in prompt_txt
        assert "RESUMEN DETERMINISTA OBLIGATORIO" in prompt_txt
        assert "XLE" in prompt_txt


def test_rag_incluye_fuentes_mismo_rubro_sin_contar_memoria_interna(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    market_db = tmp_path / "market.db"
    journal_db = tmp_path / "journal.db"
    lancedb_dir = tmp_path / "lancedb"
    embedder = _DeterministicHashEmbedder()
    _seed_causal_market_db(market_db)

    index_text_document(
        "Informe macro fechado sobre precios del crudo WTI e inventarios afectando energia y XLE.",
        source="doc:macro_energia_wti",
        filename="reporte_wti_oct.md",
        category="macro",
        doc_date="2026-10-06",
        lancedb_path=lancedb_dir,
        embedder=embedder,
    )
    index_text_document(
        "# Playbook del Rubro: energia\n\nRegla interna previa sobre XLE y DCOILWTICO.",
        source="sector_playbook:energia",
        filename="playbook_energia.md",
        category="playbook_rubro",
        doc_date="2026-10-05",
        lancedb_path=lancedb_dir,
        embedder=embedder,
    )

    monkeypatch.setenv("LLM_PROVIDER", "hybrid")
    monkeypatch.setenv("MONTHLY_TOKEN_BUDGET", "5000")

    local_client = _FakeOllamaClient(text="CAUSA_PRINCIPAL: macro\nHIPOTESIS_SIN_CONFIRMAR:\n- Prueba.")
    external_client = _FakeGeminiClient(
        text="VEREDICTO: confirmada\nCAUSA_PRINCIPAL: macro\nEVIDENCIA_FECHADA:\n- Reporte WTI."
    )

    res = explain_sector_performance(
        "energia",
        start_date="2026-09-01",
        end_date="2026-10-12",
        market_db=market_db,
        rubros_path=RUBROS_YAML,
        journal_db=journal_db,
        lancedb_path=lancedb_dir,
        embedder=embedder,
        local_client=local_client,
        external_client=external_client,
    )

    filenames = {s["filename"] for s in res.rag_sources}
    assert "reporte_wti_oct.md" in filenames
    assert "playbook_energia.md" in filenames
    # Solo el documento externo cuenta como fuente fechada (el playbook interno no).
    assert res.causal_classification["dated_evidence_count"] == 1
    assert res.causal_classification["evidence_status"] == "respaldada_con_evidencia_fechada"


def test_higiene_indexacion_rag_omite_hipotesis_local_rechazada(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    journal_db = tmp_path / "journal.db"
    lancedb_dir = tmp_path / "lancedb"
    embedder = _DeterministicHashEmbedder()

    monkeypatch.setenv("LLM_PROVIDER", "hybrid")
    monkeypatch.setenv("MONTHLY_TOKEN_BUDGET", "5000")

    local_client = _FakeOllamaClient(text="ALUCINACION_80_20_PROHIBIDA con datos inventados.")
    external_client = _FakeGeminiClient(
        text="VEREDICTO: rechazada\nCAUSA_PRINCIPAL: sectorial\nEVIDENCIA_FECHADA:\n- Rechazada."
    )

    res = review_hypothesis(
        "Revisión mineria_metales",
        sector="mineria_metales",
        as_of_date="2026-10-12",
        journal_db=journal_db,
        lancedb_path=lancedb_dir,
        embedder=embedder,
        local_client=local_client,
        external_client=external_client,
    )

    reviews = get_hypothesis_reviews(journal_db, sector="mineria_metales")
    assert len(reviews) == 1
    assert "ALUCINACION_80_20_PROHIBIDA" in reviews[0]["local_hypothesis"]

    tbl = lancedb.connect(str(lancedb_dir)).open_table("documents").to_arrow().to_pylist()
    rev_rows = [r for r in tbl if r["source"] == f"hybrid_review:{res.review_id}"]
    assert len(rev_rows) >= 1
    assert all("ALUCINACION_80_20_PROHIBIDA" not in r["text"] for r in rev_rows)
