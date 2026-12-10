"""Puerta única al LLM con registro de tokens y corte por presupuesto mensual."""

from __future__ import annotations

import json
import os
import sqlite3
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

DEFAULT_JOURNAL_DB = "/data/state/journal.db"
DEFAULT_MONTHLY_TOKEN_BUDGET = 500_000
DEFAULT_LLM_MODEL = "gemini-3.8-flash"
DEFAULT_LLM_MODEL_LIGHT = "gemini-3.5-flash-lite"
DEFAULT_LLM_PROVIDER = "hybrid"
SUPPORTED_PROVIDERS = frozenset({"gemini", "ollama", "hybrid"})
DEFAULT_OLLAMA_BASE_URL = "http://ollama:11434"
DEFAULT_OLLAMA_MODEL = "qwen2.5:7b"
DEFAULT_OLLAMA_MODEL_LIGHT = "qwen2.5:3b"
DEFAULT_OLLAMA_TIMEOUT_SECONDS = 120.0
LOCAL_MODEL_PREFIX = "ollama:"
RETRYABLE_STATUS_CODES = frozenset({429, 503})
RETRY_BACKOFF_SECONDS = (2, 4, 8)

_CREATE_LLM_USAGE_SQL = """
CREATE TABLE IF NOT EXISTS llm_usage (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    year_month TEXT NOT NULL,
    model TEXT NOT NULL,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    purpose TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_llm_usage_year_month
    ON llm_usage (year_month);
"""


class TokenBudgetExceededError(RuntimeError):
    """Se lanza cuando el consumo mensual alcanza o supera MONTHLY_TOKEN_BUDGET."""

    def __init__(self, used_tokens: int, budget: int, year_month: str) -> None:
        self.used_tokens = used_tokens
        self.budget = budget
        self.year_month = year_month
        super().__init__(
            f"Presupuesto mensual de tokens agotado para {year_month}: "
            f"{used_tokens} / {budget} tokens."
        )


def _utc_now(now: datetime | None = None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    if now.tzinfo is None:
        return now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc)


def _year_month(now: datetime | None = None) -> str:
    return _utc_now(now).strftime("%Y-%m")


def _resolve_db_path(db_path: str | Path | None = None) -> Path:
    raw = db_path or os.getenv("JOURNAL_DB") or DEFAULT_JOURNAL_DB
    return Path(raw)


def _resolve_budget(budget: int | None = None) -> int:
    if budget is not None:
        return int(budget)
    raw = os.getenv("MONTHLY_TOKEN_BUDGET")
    if raw is None or raw.strip() == "":
        return DEFAULT_MONTHLY_TOKEN_BUDGET
    return int(raw)


def _connect_journal(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.execute("PRAGMA journal_mode=DELETE;")
    return conn


def init_usage_db(db_path: str | Path | None = None) -> Path:
    """Inicializa la tabla llm_usage en journal.db usando journal_mode=DELETE."""
    resolved = _resolve_db_path(db_path)
    with _connect_journal(resolved) as conn:
        conn.executescript(_CREATE_LLM_USAGE_SQL)
    return resolved


def is_local_model(model: str) -> bool:
    """Indica si el identificador de modelo corresponde a un backend local (Ollama)."""
    return str(model or "").strip().lower().startswith(LOCAL_MODEL_PREFIX)


def resolve_provider(provider: str | None = None, *, light: bool = False) -> str:
    """Resuelve el proveedor activo ('gemini' u 'ollama') según parámetro o LLM_PROVIDER."""
    raw = (
        provider
        if provider is not None and str(provider).strip() != ""
        else os.getenv("LLM_PROVIDER", DEFAULT_LLM_PROVIDER)
    )
    normalized = str(raw).strip().lower()
    if normalized not in SUPPORTED_PROVIDERS:
        raise ValueError(
            f"LLM_PROVIDER inválido: '{raw}'. Valores permitidos: gemini, ollama, hybrid."
        )
    # En modo hybrid se prioriza local-first (Ollama); Gemini se invoca con provider='gemini'.
    _ = light
    if normalized == "hybrid":
        return "ollama"
    return normalized


def _resolve_raw_ollama_model(*, light: bool = False, model: str | None = None) -> str:
    if model:
        cleaned = str(model).strip()
        if cleaned.lower().startswith(LOCAL_MODEL_PREFIX):
            return cleaned[len(LOCAL_MODEL_PREFIX) :].strip()
        return cleaned
    if light:
        return os.getenv("OLLAMA_MODEL_LIGHT") or DEFAULT_OLLAMA_MODEL_LIGHT
    return os.getenv("OLLAMA_MODEL") or DEFAULT_OLLAMA_MODEL


def resolve_model_name(
    *,
    light: bool = False,
    model: str | None = None,
    provider: str | None = None,
) -> str:
    """Devuelve el nombre de modelo normalizado para ejecución y registro en llm_usage."""
    active_provider = resolve_provider(provider, light=light)
    if active_provider == "ollama":
        raw_model = _resolve_raw_ollama_model(light=light, model=model)
        return f"{LOCAL_MODEL_PREFIX}{raw_model}"
    if model:
        return str(model).strip()
    if light:
        return os.getenv("LLM_MODEL_LIGHT") or DEFAULT_LLM_MODEL_LIGHT
    return os.getenv("LLM_MODEL") or DEFAULT_LLM_MODEL


def get_monthly_token_usage(
    db_path: str | Path | None = None,
    year_month: str | None = None,
    *,
    include_local: bool = False,
) -> int:
    """Devuelve el total de tokens consumidos en el mes indicado (YYYY-MM).

    Por defecto excluye los modelos locales (`ollama:...`) para que el presupuesto
    mensual controle únicamente el consumo de API externa.
    """
    resolved = init_usage_db(db_path)
    ym = year_month or _year_month()
    sql = "SELECT COALESCE(SUM(total_tokens), 0) FROM llm_usage WHERE year_month = ?"
    if not include_local:
        sql += " AND lower(model) NOT LIKE 'ollama:%'"
    with _connect_journal(resolved) as conn:
        row = conn.execute(sql, (ym,)).fetchone()
    return int(row[0]) if row else 0


def check_budget(
    db_path: str | Path | None = None,
    budget: int | None = None,
    year_month: str | None = None,
) -> int:
    """Verifica el presupuesto mensual y corta si el uso alcanza o supera el tope."""
    resolved_budget = _resolve_budget(budget)
    ym = year_month or _year_month()
    used = get_monthly_token_usage(db_path=db_path, year_month=ym)
    if resolved_budget <= 0 or used >= resolved_budget:
        raise TokenBudgetExceededError(
            used_tokens=used,
            budget=resolved_budget,
            year_month=ym,
        )
    return used


def record_token_usage(
    db_path: str | Path | None = None,
    *,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    total_tokens: int | None = None,
    purpose: str = "",
    timestamp: datetime | None = None,
) -> int:
    """Registra una llamada al LLM en la tabla llm_usage de journal.db."""
    resolved = init_usage_db(db_path)
    ts = _utc_now(timestamp)
    prompt_count = max(0, int(prompt_tokens or 0))
    completion_count = max(0, int(completion_tokens or 0))
    if total_tokens is None or int(total_tokens) <= 0:
        total_count = prompt_count + completion_count
    else:
        total_count = int(total_tokens)

    with _connect_journal(resolved) as conn:
        conn.execute(
            """
            INSERT INTO llm_usage (
                timestamp, year_month, model,
                prompt_tokens, completion_tokens, total_tokens, purpose
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts.isoformat(),
                ts.strftime("%Y-%m"),
                model,
                prompt_count,
                completion_count,
                total_count,
                purpose,
            ),
        )
    return total_count


def _extract_usage(response: Any) -> tuple[int, int, int]:
    meta = getattr(response, "usage_metadata", None)
    if meta is None:
        return 0, 0, 0
    prompt_tokens = int(getattr(meta, "prompt_token_count", 0) or 0)
    completion_tokens = int(getattr(meta, "candidates_token_count", 0) or 0)
    total_tokens = int(getattr(meta, "total_token_count", 0) or 0)
    if total_tokens <= 0:
        total_tokens = prompt_tokens + completion_tokens
    return prompt_tokens, completion_tokens, total_tokens


def _build_default_client() -> Any:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY no está configurada. Defínela en .env antes de invocar llm.ask()."
        )
    from google import genai

    return genai.Client(api_key=api_key)


def _is_retryable_genai_error(exc: Exception) -> bool:
    """Devuelve True solo para errores transitorios 429 o 503 de google.genai.errors."""
    if isinstance(exc, TokenBudgetExceededError):
        return False
    from google.genai import errors as genai_errors

    return isinstance(exc, genai_errors.APIError) and getattr(exc, "code", None) in RETRYABLE_STATUS_CODES


def _ollama_http_post(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    """Envía una solicitud JSON POST al endpoint HTTP local de Ollama usando stdlib."""
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
    data = json.loads(raw) if raw else {}
    return data if isinstance(data, dict) else {}


def _resolve_ollama_timeout() -> float:
    raw = os.getenv("OLLAMA_TIMEOUT_SECONDS")
    if raw is None or raw.strip() == "":
        return DEFAULT_OLLAMA_TIMEOUT_SECONDS
    return float(raw)


def _extract_ollama_response(response: Any) -> tuple[str, int, int, int]:
    if isinstance(response, dict):
        msg = response.get("message") or {}
        if isinstance(msg, dict):
            text = msg.get("content", "")
        else:
            text = getattr(msg, "content", "")
        prompt_tokens = int(response.get("prompt_eval_count", 0) or 0)
        completion_tokens = int(response.get("eval_count", 0) or 0)
    else:
        msg = getattr(response, "message", None)
        text = getattr(msg, "content", "") if msg is not None else getattr(response, "text", "")
        prompt_tokens = int(getattr(response, "prompt_eval_count", 0) or 0)
        completion_tokens = int(getattr(response, "eval_count", 0) or 0)
    total_tokens = prompt_tokens + completion_tokens
    return (text if isinstance(text, str) else ""), prompt_tokens, completion_tokens, total_tokens


def _call_ollama(
    *,
    api_model: str,
    prompt: str,
    system_prompt: str | None = None,
    client: Any = None,
) -> tuple[str, int, int, int]:
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    if client is not None and hasattr(client, "chat"):
        response = client.chat(model=api_model, messages=messages)
        return _extract_ollama_response(response)

    base_url = (os.getenv("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_BASE_URL).rstrip("/")
    url = f"{base_url}/api/chat"
    timeout = _resolve_ollama_timeout()
    payload = {
        "model": api_model,
        "messages": messages,
        "stream": False,
    }

    max_retries = len(RETRY_BACKOFF_SECONDS)
    for attempt in range(max_retries + 1):
        try:
            data = _ollama_http_post(url, payload, timeout)
            return _extract_ollama_response(data)
        except urllib.error.HTTPError as exc:
            if exc.code in RETRYABLE_STATUS_CODES and attempt < max_retries:
                time.sleep(RETRY_BACKOFF_SECONDS[attempt])
                continue
            raise RuntimeError(f"Error HTTP {exc.code} al consultar Ollama en {url}.") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"No se pudo conectar con Ollama en {base_url}. "
                "Inicia el servicio con: docker compose --profile local-llm up -d ollama"
            ) from exc

    return "", 0, 0, 0


def _infer_provider_for_call(
    *,
    provider: str | None,
    light: bool,
    model: str | None,
    client: Any,
) -> str:
    if provider is not None and str(provider).strip() != "":
        return resolve_provider(provider, light=light)
    if model and is_local_model(model):
        return "ollama"
    if client is not None:
        if hasattr(client, "models"):
            return "gemini"
        if hasattr(client, "chat"):
            return "ollama"
    return resolve_provider(None, light=light)


def infer_provider(
    *,
    provider: str | None = None,
    light: bool = False,
    model: str | None = None,
    client: Any = None,
) -> str:
    """Resuelve el backend efectivo ('ollama' o 'gemini') que se usará para una llamada."""
    return _infer_provider_for_call(
        provider=provider,
        light=light,
        model=model,
        client=client,
    )


def ask(
    prompt: str,
    *,
    system_prompt: str | None = None,
    light: bool = False,
    model: str | None = None,
    provider: str | None = None,
    purpose: str = "",
    db_path: str | Path | None = None,
    budget: int | None = None,
    client: Any = None,
    now: datetime | None = None,
) -> str:
    """Única puerta de salida hacia el LLM (Gemini externo u Ollama local).

    Para Gemini verifica el presupuesto mensual antes de llamar al modelo y registra
    los tokens en ``llm_usage``. Para Ollama local registra el uso con prefijo
    ``ollama:`` sin consumir ni bloquearse por ``MONTHLY_TOKEN_BUDGET``.
    """
    load_dotenv()

    resolved_db = _resolve_db_path(db_path)
    ts = _utc_now(now)
    ym = ts.strftime("%Y-%m")

    active_provider = _infer_provider_for_call(
        provider=provider,
        light=light,
        model=model,
        client=client,
    )

    if active_provider == "ollama":
        raw_ollama_model = _resolve_raw_ollama_model(light=light, model=model)
        recorded_model = f"{LOCAL_MODEL_PREFIX}{raw_ollama_model}"
        text, prompt_tokens, completion_tokens, total_tokens = _call_ollama(
            api_model=raw_ollama_model,
            prompt=prompt,
            system_prompt=system_prompt,
            client=client,
        )
        record_token_usage(
            db_path=resolved_db,
            model=recorded_model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            purpose=purpose,
            timestamp=ts,
        )
        return text

    # Corte automático antes de consumir tokens externos adicionales.
    check_budget(db_path=resolved_db, budget=budget, year_month=ym)

    if model:
        resolved_model = model
    elif light:
        resolved_model = os.getenv("LLM_MODEL_LIGHT") or DEFAULT_LLM_MODEL_LIGHT
    else:
        resolved_model = os.getenv("LLM_MODEL") or DEFAULT_LLM_MODEL

    active_client = client if client is not None else _build_default_client()

    kwargs: dict[str, Any] = {
        "model": resolved_model,
        "contents": prompt,
    }
    if system_prompt:
        kwargs["config"] = {"system_instruction": system_prompt}

    max_retries = len(RETRY_BACKOFF_SECONDS)
    for attempt in range(max_retries + 1):
        try:
            response = active_client.models.generate_content(**kwargs)
            break
        except Exception as exc:
            if not _is_retryable_genai_error(exc) or attempt >= max_retries:
                raise
            time.sleep(RETRY_BACKOFF_SECONDS[attempt])

    prompt_tokens, completion_tokens, total_tokens = _extract_usage(response)
    record_token_usage(
        db_path=resolved_db,
        model=resolved_model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        purpose=purpose,
        timestamp=ts,
    )

    text = getattr(response, "text", None)
    return text if isinstance(text, str) else ""
