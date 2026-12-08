"""Registro y consulta de decisiones, alertas y consultas en journal.db."""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from dotenv import load_dotenv

from src.agent.llm import DEFAULT_JOURNAL_DB, init_usage_db
from src.engine.validator import PolicyAlert

_JOURNAL_TABLES_SQL = """
CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    action TEXT NOT NULL,
    ticker TEXT NOT NULL DEFAULT '',
    rationale TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'proposed',
    metrics_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_decisions_timestamp
    ON decisions (timestamp);

CREATE TABLE IF NOT EXISTS validator_alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    decision_id INTEGER REFERENCES decisions(id),
    code TEXT NOT NULL,
    severity TEXT NOT NULL,
    rule TEXT NOT NULL,
    asset TEXT DEFAULT '',
    actual REAL NOT NULL DEFAULT 0.0,
    limit_value REAL NOT NULL DEFAULT 0.0,
    message TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_validator_alerts_timestamp
    ON validator_alerts (timestamp);

CREATE TABLE IF NOT EXISTS agent_queries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    question TEXT NOT NULL,
    summary TEXT NOT NULL,
    context_json TEXT NOT NULL DEFAULT '{}',
    model TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_agent_queries_timestamp
    ON agent_queries (timestamp);

CREATE TABLE IF NOT EXISTS paper_orders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    decision_id INTEGER REFERENCES decisions(id),
    mode TEXT NOT NULL,
    dry_run INTEGER NOT NULL DEFAULT 1,
    ticker TEXT NOT NULL,
    bloque TEXT NOT NULL DEFAULT '',
    action TEXT NOT NULL,
    quantity REAL NOT NULL DEFAULT 0.0,
    amount_base REAL NOT NULL DEFAULT 0.0,
    estimated_cost_base REAL NOT NULL DEFAULT 0.0,
    broker_order_id TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL,
    reason TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_paper_orders_timestamp
    ON paper_orders (timestamp);

CREATE TABLE IF NOT EXISTS simulated_portfolios (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    capital_pen REAL NOT NULL,
    fx_rate REAL NOT NULL,
    capital_usd REAL NOT NULL,
    start_date TEXT NOT NULL,
    allocations_json TEXT NOT NULL,
    expected_return REAL NOT NULL,
    expected_volatility REAL NOT NULL,
    thesis_text TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'open'
);

CREATE INDEX IF NOT EXISTS idx_simulated_portfolios_created_at
    ON simulated_portfolios (created_at);

CREATE TABLE IF NOT EXISTS simulation_reviews (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    simulation_id INTEGER NOT NULL REFERENCES simulated_portfolios(id),
    evaluated_at TEXT NOT NULL,
    end_date TEXT NOT NULL,
    predicted_return REAL NOT NULL,
    actual_return REAL NOT NULL,
    return_diff REAL NOT NULL,
    actual_value_usd REAL NOT NULL,
    actual_value_pen REAL NOT NULL,
    attribution_json TEXT NOT NULL,
    analysis_markdown TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_simulation_reviews_simulation_id
    ON simulation_reviews (simulation_id);

CREATE TABLE IF NOT EXISTS hypothesis_reviews (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    topic TEXT NOT NULL,
    sector TEXT NOT NULL DEFAULT '',
    simulation_id INTEGER REFERENCES simulated_portfolios(id),
    local_model TEXT NOT NULL,
    external_model TEXT NOT NULL DEFAULT '',
    external_status TEXT NOT NULL DEFAULT 'reviewed',
    verdict TEXT NOT NULL DEFAULT 'pendiente',
    local_hypothesis TEXT NOT NULL,
    external_critique TEXT NOT NULL DEFAULT '',
    consensus_markdown TEXT NOT NULL,
    deterministic_data_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_hypothesis_reviews_created_at
    ON hypothesis_reviews (created_at);
"""


def _resolve_journal_path(db_path: str | Path | None = None) -> Path:
    raw = db_path or os.getenv("JOURNAL_DB") or DEFAULT_JOURNAL_DB
    return Path(raw)


def _utc_iso(ts: datetime | None = None) -> str:
    if ts is None:
        return datetime.now(timezone.utc).isoformat()
    if ts.tzinfo is None:
        return ts.replace(tzinfo=timezone.utc).isoformat()
    return ts.astimezone(timezone.utc).isoformat()


def _connect_journal(db_path: str | Path, *, read_only: bool = False) -> sqlite3.Connection:
    path = Path(db_path)
    if read_only:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        return conn
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.execute("PRAGMA journal_mode=DELETE;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.row_factory = sqlite3.Row
    return conn


def init_journal_db(db_path: str | Path | None = None) -> Path:
    """Inicializa decisions, validator_alerts y agent_queries preservando llm_usage."""
    load_dotenv()
    resolved = init_usage_db(_resolve_journal_path(db_path))
    with _connect_journal(resolved, read_only=False) as conn:
        conn.executescript(_JOURNAL_TABLES_SQL)
        conn.execute("PRAGMA journal_mode=DELETE;")
    return resolved


def log_decision(
    db_path: str | Path | None = None,
    *,
    action: str,
    rationale: str,
    ticker: str = "",
    status: str = "proposed",
    metrics: dict[str, Any] | None = None,
    timestamp: datetime | None = None,
) -> int:
    """Registra una decisión de inversión en journal.db y devuelve su id."""
    resolved = init_journal_db(db_path)
    ts = _utc_iso(timestamp)
    payload = json.dumps(metrics or {}, ensure_ascii=False, sort_keys=True)
    with _connect_journal(resolved, read_only=False) as conn:
        cursor = conn.execute(
            """
            INSERT INTO decisions (timestamp, action, ticker, rationale, status, metrics_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (ts, action.strip(), ticker.strip().upper(), rationale.strip(), status.strip(), payload),
        )
        return int(cursor.lastrowid)


def log_validator_alerts(
    db_path: str | Path | None,
    alerts: Iterable[PolicyAlert],
    *,
    decision_id: int | None = None,
    timestamp: datetime | None = None,
) -> int:
    """Registra alertas producidas por validator.py en journal.db."""
    alert_list = list(alerts)
    resolved = init_journal_db(db_path)
    if not alert_list:
        return 0
    ts = _utc_iso(timestamp)
    rows = [
        (
            ts,
            decision_id,
            a.code,
            a.severity,
            a.rule,
            a.asset or "",
            float(a.actual),
            float(a.limit),
            a.message,
        )
        for a in alert_list
    ]
    with _connect_journal(resolved, read_only=False) as conn:
        conn.executemany(
            """
            INSERT INTO validator_alerts (
                timestamp, decision_id, code, severity, rule, asset, actual, limit_value, message
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
    return len(rows)


def log_agent_query(
    db_path: str | Path | None = None,
    *,
    question: str,
    summary: str,
    context: dict[str, Any] | None = None,
    model: str = "",
    timestamp: datetime | None = None,
) -> int:
    """Registra una consulta respondida por el orquestador en journal.db."""
    resolved = init_journal_db(db_path)
    ts = _utc_iso(timestamp)
    payload = json.dumps(context or {}, ensure_ascii=False, sort_keys=True)
    with _connect_journal(resolved, read_only=False) as conn:
        cursor = conn.execute(
            """
            INSERT INTO agent_queries (timestamp, question, summary, context_json, model)
            VALUES (?, ?, ?, ?, ?)
            """,
            (ts, question.strip(), summary.strip(), payload, model.strip()),
        )
        return int(cursor.lastrowid)


def get_recent_decisions(
    db_path: str | Path | None = None,
    *,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Devuelve las decisiones más recientes registradas en journal.db."""
    resolved = _resolve_journal_path(db_path)
    if not resolved.exists():
        return []
    with _connect_journal(resolved, read_only=True) as conn:
        rows = conn.execute(
            """
            SELECT id, timestamp, action, ticker, rationale, status, metrics_json
            FROM decisions
            ORDER BY id DESC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
    return [
        {
            "id": int(r["id"]),
            "timestamp": r["timestamp"],
            "action": r["action"],
            "ticker": r["ticker"],
            "rationale": r["rationale"],
            "status": r["status"],
            "metrics": json.loads(r["metrics_json"] or "{}"),
        }
        for r in rows
    ]


def get_recent_alerts(
    db_path: str | Path | None = None,
    *,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Devuelve las alertas recientes del validador registradas en journal.db."""
    resolved = _resolve_journal_path(db_path)
    if not resolved.exists():
        return []
    with _connect_journal(resolved, read_only=True) as conn:
        rows = conn.execute(
            """
            SELECT id, timestamp, decision_id, code, severity, rule, asset, actual, limit_value, message
            FROM validator_alerts
            ORDER BY id DESC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
    return [dict(r) for r in rows]


def get_recent_queries(
    db_path: str | Path | None = None,
    *,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Devuelve las consultas recientes del agente registradas en journal.db."""
    resolved = _resolve_journal_path(db_path)
    if not resolved.exists():
        return []
    with _connect_journal(resolved, read_only=True) as conn:
        rows = conn.execute(
            """
            SELECT id, timestamp, question, summary, context_json, model
            FROM agent_queries
            ORDER BY id DESC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
    return [
        {
            "id": int(r["id"]),
            "timestamp": r["timestamp"],
            "question": r["question"],
            "summary": r["summary"],
            "context": json.loads(r["context_json"] or "{}"),
            "model": r["model"],
        }
        for r in rows
    ]


def log_paper_order(
    db_path: str | Path | None = None,
    *,
    mode: str,
    dry_run: bool,
    ticker: str,
    action: str,
    quantity: float,
    amount_base: float,
    estimated_cost_base: float = 0.0,
    bloque: str = "",
    broker_order_id: str = "",
    status: str = "dry_run",
    reason: str = "",
    decision_id: int | None = None,
    timestamp: datetime | None = None,
) -> int:
    """Registra una orden (dry-run, bloqueada o enviada a paper) en paper_orders."""
    resolved = init_journal_db(db_path)
    ts = _utc_iso(timestamp)
    with _connect_journal(resolved, read_only=False) as conn:
        cursor = conn.execute(
            """
            INSERT INTO paper_orders (
                timestamp, decision_id, mode, dry_run, ticker, bloque,
                action, quantity, amount_base, estimated_cost_base,
                broker_order_id, status, reason
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts,
                decision_id,
                mode.strip().lower(),
                1 if dry_run else 0,
                ticker.strip().upper(),
                bloque.strip(),
                action.strip().upper(),
                float(quantity),
                float(amount_base),
                float(estimated_cost_base),
                broker_order_id.strip(),
                status.strip(),
                reason.strip(),
            ),
        )
        return int(cursor.lastrowid)


def get_recent_paper_orders(
    db_path: str | Path | None = None,
    *,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Devuelve las órdenes recientes registradas en paper_orders."""
    resolved = _resolve_journal_path(db_path)
    if not resolved.exists():
        return []
    with _connect_journal(resolved, read_only=True) as conn:
        rows = conn.execute(
            """
            SELECT id, timestamp, decision_id, mode, dry_run, ticker, bloque,
                   action, quantity, amount_base, estimated_cost_base,
                   broker_order_id, status, reason
            FROM paper_orders
            ORDER BY id DESC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
    return [dict(r) for r in rows]


def create_simulated_portfolio(
    db_path: str | Path | None = None,
    *,
    capital_pen: float,
    fx_rate: float,
    capital_usd: float,
    start_date: str,
    allocations: list[dict[str, Any]] | dict[str, Any],
    expected_return: float,
    expected_volatility: float,
    thesis_text: str = "",
    status: str = "open",
    created_at: datetime | None = None,
) -> int:
    """Guarda una cartera simulada en PEN/USD dentro de simulated_portfolios."""
    resolved = init_journal_db(db_path)
    ts = _utc_iso(created_at)
    payload = json.dumps(allocations, ensure_ascii=False, sort_keys=True)
    with _connect_journal(resolved, read_only=False) as conn:
        cursor = conn.execute(
            """
            INSERT INTO simulated_portfolios (
                created_at, capital_pen, fx_rate, capital_usd, start_date,
                allocations_json, expected_return, expected_volatility, thesis_text, status
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts,
                float(capital_pen),
                float(fx_rate),
                float(capital_usd),
                str(start_date)[:10],
                payload,
                float(expected_return),
                float(expected_volatility),
                thesis_text.strip(),
                status.strip(),
            ),
        )
        return int(cursor.lastrowid)


def get_simulated_portfolio(
    db_path: str | Path | None = None,
    simulation_id: int = 0,
) -> dict[str, Any] | None:
    """Obtiene una simulación de simulated_portfolios por su id."""
    resolved = _resolve_journal_path(db_path)
    if not resolved.exists():
        return None
    with _connect_journal(resolved, read_only=True) as conn:
        row = conn.execute(
            """
            SELECT id, created_at, capital_pen, fx_rate, capital_usd, start_date,
                   allocations_json, expected_return, expected_volatility, thesis_text, status
            FROM simulated_portfolios
            WHERE id = ?
            """,
            (int(simulation_id),),
        ).fetchone()
    if row is None:
        return None
    return {
        "id": int(row["id"]),
        "created_at": row["created_at"],
        "capital_pen": float(row["capital_pen"]),
        "fx_rate": float(row["fx_rate"]),
        "capital_usd": float(row["capital_usd"]),
        "start_date": row["start_date"],
        "allocations": json.loads(row["allocations_json"] or "[]"),
        "expected_return": float(row["expected_return"]),
        "expected_volatility": float(row["expected_volatility"]),
        "thesis_text": row["thesis_text"],
        "status": row["status"],
    }


def update_simulated_portfolio_status(
    db_path: str | Path | None = None,
    simulation_id: int = 0,
    status: str = "evaluated",
) -> None:
    """Actualiza el estado de una simulación existente en simulated_portfolios."""
    resolved = init_journal_db(db_path)
    with _connect_journal(resolved, read_only=False) as conn:
        conn.execute(
            "UPDATE simulated_portfolios SET status = ? WHERE id = ?",
            (status.strip(), int(simulation_id)),
        )


def list_simulated_portfolios(
    db_path: str | Path | None = None,
    *,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Lista las simulaciones registradas en simulated_portfolios."""
    resolved = _resolve_journal_path(db_path)
    if not resolved.exists():
        return []
    with _connect_journal(resolved, read_only=True) as conn:
        rows = conn.execute(
            """
            SELECT id, created_at, capital_pen, fx_rate, capital_usd, start_date,
                   allocations_json, expected_return, expected_volatility, thesis_text, status
            FROM simulated_portfolios
            ORDER BY id DESC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
    return [
        {
            "id": int(r["id"]),
            "created_at": r["created_at"],
            "capital_pen": float(r["capital_pen"]),
            "fx_rate": float(r["fx_rate"]),
            "capital_usd": float(r["capital_usd"]),
            "start_date": r["start_date"],
            "allocations": json.loads(r["allocations_json"] or "[]"),
            "expected_return": float(r["expected_return"]),
            "expected_volatility": float(r["expected_volatility"]),
            "thesis_text": r["thesis_text"],
            "status": r["status"],
        }
        for r in rows
    ]


def create_simulation_review(
    db_path: str | Path | None = None,
    *,
    simulation_id: int,
    end_date: str,
    predicted_return: float,
    actual_return: float,
    return_diff: float,
    actual_value_usd: float,
    actual_value_pen: float,
    attribution: dict[str, Any] | list[dict[str, Any]],
    analysis_markdown: str,
    evaluated_at: datetime | None = None,
) -> int:
    """Registra una evaluación post-mortem en simulation_reviews."""
    resolved = init_journal_db(db_path)
    ts = _utc_iso(evaluated_at)
    payload = json.dumps(attribution, ensure_ascii=False, sort_keys=True)
    with _connect_journal(resolved, read_only=False) as conn:
        cursor = conn.execute(
            """
            INSERT INTO simulation_reviews (
                simulation_id, evaluated_at, end_date, predicted_return, actual_return,
                return_diff, actual_value_usd, actual_value_pen, attribution_json, analysis_markdown
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                int(simulation_id),
                ts,
                str(end_date)[:10],
                float(predicted_return),
                float(actual_return),
                float(return_diff),
                float(actual_value_usd),
                float(actual_value_pen),
                payload,
                analysis_markdown.strip(),
            ),
        )
        return int(cursor.lastrowid)


def get_simulation_reviews(
    db_path: str | Path | None = None,
    *,
    simulation_id: int | None = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Lista las evaluaciones post-mortem registradas en simulation_reviews."""
    resolved = _resolve_journal_path(db_path)
    if not resolved.exists():
        return []
    with _connect_journal(resolved, read_only=True) as conn:
        if simulation_id is not None:
            rows = conn.execute(
                """
                SELECT id, simulation_id, evaluated_at, end_date, predicted_return, actual_return,
                       return_diff, actual_value_usd, actual_value_pen, attribution_json, analysis_markdown
                FROM simulation_reviews
                WHERE simulation_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(simulation_id), int(limit)),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, simulation_id, evaluated_at, end_date, predicted_return, actual_return,
                       return_diff, actual_value_usd, actual_value_pen, attribution_json, analysis_markdown
                FROM simulation_reviews
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
    return [
        {
            "id": int(r["id"]),
            "simulation_id": int(r["simulation_id"]),
            "evaluated_at": r["evaluated_at"],
            "end_date": r["end_date"],
            "predicted_return": float(r["predicted_return"]),
            "actual_return": float(r["actual_return"]),
            "return_diff": float(r["return_diff"]),
            "actual_value_usd": float(r["actual_value_usd"]),
            "actual_value_pen": float(r["actual_value_pen"]),
            "attribution": json.loads(r["attribution_json"] or "{}"),
            "analysis_markdown": r["analysis_markdown"],
        }
        for r in rows
    ]


def create_hypothesis_review(
    db_path: str | Path | None = None,
    *,
    topic: str,
    local_model: str,
    local_hypothesis: str,
    consensus_markdown: str,
    sector: str = "",
    simulation_id: int | None = None,
    external_model: str = "",
    external_status: str = "reviewed",
    verdict: str = "pendiente",
    external_critique: str = "",
    deterministic_data: dict[str, Any] | None = None,
    created_at: datetime | None = None,
) -> int:
    """Registra una hipótesis local y su revisión externa en hypothesis_reviews."""
    resolved = init_journal_db(db_path)
    ts = _utc_iso(created_at)
    payload = json.dumps(deterministic_data or {}, ensure_ascii=False, sort_keys=True)
    with _connect_journal(resolved, read_only=False) as conn:
        cursor = conn.execute(
            """
            INSERT INTO hypothesis_reviews (
                created_at, topic, sector, simulation_id, local_model,
                external_model, external_status, verdict, local_hypothesis,
                external_critique, consensus_markdown, deterministic_data_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts,
                topic.strip(),
                sector.strip(),
                int(simulation_id) if simulation_id is not None else None,
                local_model.strip(),
                external_model.strip(),
                external_status.strip(),
                verdict.strip(),
                local_hypothesis.strip(),
                external_critique.strip(),
                consensus_markdown.strip(),
                payload,
            ),
        )
        return int(cursor.lastrowid)


def get_hypothesis_reviews(
    db_path: str | Path | None = None,
    *,
    sector: str | None = None,
    simulation_id: int | None = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Lista las revisiones híbridas de hipótesis registradas en hypothesis_reviews."""
    resolved = _resolve_journal_path(db_path)
    if not resolved.exists():
        return []

    clauses: list[str] = []
    params: list[Any] = []
    if sector is not None and sector.strip():
        clauses.append("lower(sector) = ?")
        params.append(sector.strip().lower())
    if simulation_id is not None:
        clauses.append("simulation_id = ?")
        params.append(int(simulation_id))

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(int(limit))

    with _connect_journal(resolved, read_only=True) as conn:
        rows = conn.execute(
            f"""
            SELECT id, created_at, topic, sector, simulation_id, local_model,
                   external_model, external_status, verdict, local_hypothesis,
                   external_critique, consensus_markdown, deterministic_data_json
            FROM hypothesis_reviews
            {where_sql}
            ORDER BY id DESC
            LIMIT ?
            """,
            params,
        ).fetchall()

    return [
        {
            "id": int(r["id"]),
            "created_at": r["created_at"],
            "topic": r["topic"],
            "sector": r["sector"],
            "simulation_id": int(r["simulation_id"]) if r["simulation_id"] is not None else None,
            "local_model": r["local_model"],
            "external_model": r["external_model"],
            "external_status": r["external_status"],
            "verdict": r["verdict"],
            "local_hypothesis": r["local_hypothesis"],
            "external_critique": r["external_critique"],
            "consensus_markdown": r["consensus_markdown"],
            "deterministic_data": json.loads(r["deterministic_data_json"] or "{}"),
        }
        for r in rows
    ]
