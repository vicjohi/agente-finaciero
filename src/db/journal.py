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
