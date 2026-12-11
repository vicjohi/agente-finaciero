"""Pruebas unitarias de Fase 0 y Fase 1 (sin llamadas reales a internet)."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from src.agent.llm import (
    TokenBudgetExceededError,
    ask,
    get_monthly_token_usage,
    record_token_usage,
)
from src.jobs.fetch_models import fetch_embedding_model
from src.jobs.ping import check_lancedb, check_sqlite

ROOT_DIR = Path(__file__).resolve().parent.parent
POLICY_YAML = ROOT_DIR / "config" / "politica.yaml"
POLICY_MD = ROOT_DIR / "config" / "politica_inversion.md"


class _FakeModels:
    def __init__(
        self,
        text: str = "Respuesta simulada",
        prompt_tokens: int = 100,
        completion_tokens: int = 50,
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


class _FakeGenAIClient:
    def __init__(
        self,
        text: str = "Respuesta simulada",
        prompt_tokens: int = 100,
        completion_tokens: int = 50,
    ) -> None:
        self.models = _FakeModels(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )


def test_politica_markdown_existe() -> None:
    assert POLICY_MD.is_file(), "Debe existir config/politica_inversion.md"
    content = POLICY_MD.read_text(encoding="utf-8")
    assert "VWRA" in content
    assert "5%" in content
    assert "6 meses" in content


def test_politica_yaml_estructura_y_limites() -> None:
    assert POLICY_YAML.is_file(), "Debe existir config/politica.yaml"
    data = yaml.safe_load(POLICY_YAML.read_text(encoding="utf-8"))
    assert isinstance(data, dict)

    required_keys = {
        "moneda_base",
        "benchmark_retorno",
        "bloques",
        "banda_rebalanceo",
        "liquidez_meses_gasto",
        "ter_max",
        "costo_operacion_max_pct",
    }
    assert required_keys.issubset(data.keys())

    assert data["moneda_base"] in {"USD", "PEN", "EUR"}
    benchmark = data["benchmark_retorno"]
    assert isinstance(benchmark, dict) and len(benchmark) >= 2
    assert sum(benchmark.values()) == pytest.approx(1.0)

    nucleo = data["bloques"]["nucleo"]
    satelites = data["bloques"]["satelites"]
    assert 0 < nucleo["min"] < nucleo["max"] <= 1.0
    assert 0 < satelites["max_por_activo"] <= satelites["max_total"] < 1.0

    assert data["banda_rebalanceo"] == pytest.approx(0.05)
    assert data["liquidez_meses_gasto"] == 6
    assert 0 < data["ter_max"] <= 0.0025
    assert 0 < data["costo_operacion_max_pct"] <= 0.0065

    universo = data.get("universo_etfs", [])
    assert 10 <= len(universo) <= 15
    tickers = [etf["ticker"] for etf in universo]
    assert len(tickers) == len(set(tickers))
    for etf in universo:
        assert etf["ter"] <= data["ter_max"]


def test_llm_ask_registra_tokens_y_usa_journal_mode_delete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    journal_db = tmp_path / "journal.db"
    monkeypatch.setenv("LLM_MODEL", "gemini-test-main")
    monkeypatch.setenv("LLM_MODEL_LIGHT", "gemini-test-light")
    fake_client = _FakeGenAIClient(text="OK", prompt_tokens=120, completion_tokens=30)
    fixed_now = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)

    reply = ask(
        "Resume mi política",
        system_prompt="Regla: Python calcula.",
        purpose="unit_test",
        db_path=journal_db,
        budget=1000,
        client=fake_client,
        now=fixed_now,
    )

    assert reply == "OK"
    assert len(fake_client.models.calls) == 1
    assert fake_client.models.calls[0]["model"] == "gemini-test-main"
    assert fake_client.models.calls[0]["config"] == {
        "system_instruction": "Regla: Python calcula."
    }

    assert get_monthly_token_usage(journal_db, year_month="2026-12") == 150

    conn = sqlite3.connect(str(journal_db))
    try:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        row = conn.execute(
            "SELECT year_month, model, prompt_tokens, completion_tokens, total_tokens, purpose "
            "FROM llm_usage"
        ).fetchone()
    finally:
        conn.close()

    assert str(mode).lower() == "delete"
    assert row == ("2026-12", "gemini-test-main", 120, 30, 150, "unit_test")


def test_llm_ask_corta_automaticamente_al_superar_presupuesto(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    journal_db = tmp_path / "journal.db"
    monkeypatch.setenv("MONTHLY_TOKEN_BUDGET", "200")
    fake_client = _FakeGenAIClient(text="OK", prompt_tokens=150, completion_tokens=60)
    fixed_now = datetime(2026, 12, 5, 14, 0, tzinfo=timezone.utc)

    # Primera llamada: uso previo = 0 < 200 -> permitida, registra 210 tokens.
    ask(
        "Primera consulta",
        light=True,
        purpose="call_1",
        db_path=journal_db,
        client=fake_client,
        now=fixed_now,
    )
    assert len(fake_client.models.calls) == 1
    assert get_monthly_token_usage(journal_db, year_month="2026-12") == 210

    # Segunda llamada en el mismo mes: 210 >= 200 -> corte automático sin llamar al cliente.
    with pytest.raises(TokenBudgetExceededError) as exc_info:
        ask(
            "Segunda consulta bloqueada",
            purpose="call_2",
            db_path=journal_db,
            client=fake_client,
            now=fixed_now,
        )

    assert exc_info.value.used_tokens == 210
    assert exc_info.value.budget == 200
    assert exc_info.value.year_month == "2026-12"
    assert len(fake_client.models.calls) == 1


def test_llm_presupuesto_es_mensual_y_no_arrastra_mes_anterior(tmp_path: Path) -> None:
    journal_db = tmp_path / "journal.db"
    prev_month = datetime(2026, 11, 28, 10, 0, tzinfo=timezone.utc)
    curr_month = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)

    record_token_usage(
        db_path=journal_db,
        model="gemini-3.8-flash",
        prompt_tokens=400,
        completion_tokens=200,
        purpose="mes_anterior",
        timestamp=prev_month,
    )
    assert get_monthly_token_usage(journal_db, year_month="2026-11") == 600
    assert get_monthly_token_usage(journal_db, year_month="2026-12") == 0

    fake_client = _FakeGenAIClient(text="Nuevo mes", prompt_tokens=25, completion_tokens=25)
    reply = ask(
        "Consulta de diciembre",
        db_path=journal_db,
        budget=500,
        client=fake_client,
        now=curr_month,
    )
    assert reply == "Nuevo mes"
    assert get_monthly_token_usage(journal_db, year_month="2026-12") == 50


def test_llm_sin_api_key_falla_sin_llamar_red(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    journal_db = tmp_path / "journal.db"
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        ask("Hola", db_path=journal_db, budget=1000)


def test_ping_sqlite_y_lancedb_offline(tmp_path: Path) -> None:
    db_file = tmp_path / "market.db"
    ok_w, msg_w = check_sqlite(db_file, writable=True)
    assert ok_w, msg_w

    ok_ro, msg_ro = check_sqlite(db_file, writable=False)
    assert ok_ro, msg_ro

    ok_lance, msg_lance = check_lancedb(tmp_path / "lancedb")
    assert ok_lance, msg_lance


def test_llm_ask_modo_ligero_usa_llm_model_light(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    journal_db = tmp_path / "journal.db"
    monkeypatch.setenv("LLM_MODEL", "gemini-test-main")
    monkeypatch.setenv("LLM_MODEL_LIGHT", "gemini-test-light")
    fake_client = _FakeGenAIClient(text="Clasificado", prompt_tokens=20, completion_tokens=10)
    fixed_now = datetime(2026, 12, 5, 16, 0, tzinfo=timezone.utc)

    reply = ask(
        "Clasifica este gasto",
        light=True,
        purpose="clasificacion_ligera",
        db_path=journal_db,
        budget=500,
        client=fake_client,
        now=fixed_now,
    )

    assert reply == "Clasificado"
    assert len(fake_client.models.calls) == 1
    assert fake_client.models.calls[0]["model"] == "gemini-test-light"


def test_fetch_models_bloquea_cuando_hf_hub_offline_activo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(RuntimeError, match="HF_HUB_OFFLINE=1"):
        fetch_embedding_model(model_name="BAAI/bge-m3", hf_home=tmp_path)


def _make_genai_error(code: int, message: str):
    from google.genai import errors as genai_errors

    payload = SimpleNamespace(body_segments=[{"error": {"message": message, "status": "ERR"}}])
    if code >= 500:
        return genai_errors.ServerError(code, payload)
    return genai_errors.ClientError(code, payload)


class _SequenceModels:
    def __init__(self, outcomes: list[object]) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict] = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class _SequenceClient:
    def __init__(self, outcomes: list[object]) -> None:
        self.models = _SequenceModels(outcomes)


def test_llm_ask_reintenta_429_y_503_con_backoff_y_registra_en_exito(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.agent.llm as llm_mod

    journal_db = tmp_path / "journal.db"
    sleeps: list[float] = []
    monkeypatch.setattr(llm_mod.time, "sleep", lambda sec: sleeps.append(sec))

    ok_resp = SimpleNamespace(
        text="Recuperado tras reintentos",
        usage_metadata=SimpleNamespace(
            prompt_token_count=40,
            candidates_token_count=15,
            total_token_count=55,
        ),
    )
    client = _SequenceClient(
        [
            _make_genai_error(503, "Service unavailable"),
            _make_genai_error(429, "Rate limit exceeded"),
            ok_resp,
        ]
    )
    fixed_now = datetime(2026, 12, 5, 18, 0, tzinfo=timezone.utc)

    reply = ask(
        "Prueba resiliencia",
        purpose="retry_ok",
        db_path=journal_db,
        budget=1000,
        client=client,
        now=fixed_now,
    )

    assert reply == "Recuperado tras reintentos"
    assert len(client.models.calls) == 3
    assert sleeps == [2, 4]
    assert get_monthly_token_usage(journal_db, year_month="2026-12") == 55


def test_llm_ask_falla_tras_agotar_reintentos_sin_registrar_tokens(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from google.genai import errors as genai_errors
    import src.agent.llm as llm_mod

    journal_db = tmp_path / "journal.db"
    sleeps: list[float] = []
    monkeypatch.setattr(llm_mod.time, "sleep", lambda sec: sleeps.append(sec))

    client = _SequenceClient([_make_genai_error(503, "Down")] * 4)
    fixed_now = datetime(2026, 12, 5, 18, 5, tzinfo=timezone.utc)

    with pytest.raises(genai_errors.ServerError):
        ask(
            "Fallo persistente",
            purpose="retry_exhausted",
            db_path=journal_db,
            budget=1000,
            client=client,
            now=fixed_now,
        )

    assert len(client.models.calls) == 4
    assert sleeps == [2, 4, 8]
    assert get_monthly_token_usage(journal_db, year_month="2026-12") == 0


@pytest.mark.parametrize("status_code", [400, 401, 403])
def test_llm_ask_no_reintenta_errores_cliente_no_recuperables(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
) -> None:
    from google.genai import errors as genai_errors
    import src.agent.llm as llm_mod

    journal_db = tmp_path / "journal.db"
    sleeps: list[float] = []
    monkeypatch.setattr(llm_mod.time, "sleep", lambda sec: sleeps.append(sec))

    client = _SequenceClient([_make_genai_error(status_code, "Bad client request")])
    fixed_now = datetime(2026, 12, 5, 18, 10, tzinfo=timezone.utc)

    with pytest.raises(genai_errors.ClientError):
        ask(
            "Error de cliente",
            purpose="client_error",
            db_path=journal_db,
            budget=1000,
            client=client,
            now=fixed_now,
        )

    assert len(client.models.calls) == 1
    assert sleeps == []
    assert get_monthly_token_usage(journal_db, year_month="2026-12") == 0
