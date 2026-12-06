"""Puerta única al LLM con registro de tokens y corte por presupuesto mensual."""

from __future__ import annotations

import os
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

DEFAULT_JOURNAL_DB = "/data/state/journal.db"
DEFAULT_MONTHLY_TOKEN_BUDGET = 500_000
DEFAULT_LLM_MODEL = "gemini-3.8-flash"
DEFAULT_LLM_MODEL_LIGHT = "gemini-3.5-flash-lite"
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


def get_monthly_token_usage(
    db_path: str | Path | None = None,
    year_month: str | None = None,
) -> int:
    """Devuelve el total de tokens consumidos en el mes indicado (YYYY-MM)."""
    resolved = init_usage_db(db_path)
    ym = year_month or _year_month()
    with _connect_journal(resolved) as conn:
        row = conn.execute(
            "SELECT COALESCE(SUM(total_tokens), 0) FROM llm_usage WHERE year_month = ?",
            (ym,),
        ).fetchone()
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


def ask(
    prompt: str,
    *,
    system_prompt: str | None = None,
    light: bool = False,
    model: str | None = None,
    purpose: str = "",
    db_path: str | Path | None = None,
    budget: int | None = None,
    client: Any = None,
    now: datetime | None = None,
) -> str:
    """Única puerta de salida hacia el LLM.

    Verifica el presupuesto mensual antes de llamar al modelo y registra los tokens
    consumidos en la tabla ``llm_usage`` de ``journal.db``.
    """
    load_dotenv()

    resolved_db = _resolve_db_path(db_path)
    ts = _utc_now(now)
    ym = ts.strftime("%Y-%m")

    # Corte automático antes de consumir tokens adicionales.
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
