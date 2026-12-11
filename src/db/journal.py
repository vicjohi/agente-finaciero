"""Registro y consulta de decisiones, alertas y consultas en journal.db."""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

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
    amount_usd REAL,
    fx_pen_usd REAL,
    proposal_hash TEXT NOT NULL DEFAULT '',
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

CREATE TABLE IF NOT EXISTS sector_playbooks (
    sector TEXT PRIMARY KEY,
    updated_at TEXT NOT NULL,
    last_as_of TEXT NOT NULL DEFAULT '',
    review_count INTEGER NOT NULL DEFAULT 0,
    confirmed_count INTEGER NOT NULL DEFAULT 0,
    dominant_causes_json TEXT NOT NULL DEFAULT '{}',
    dated_evidence_rules_json TEXT NOT NULL DEFAULT '[]',
    unconfirmed_hypotheses_json TEXT NOT NULL DEFAULT '[]',
    latest_metrics_json TEXT NOT NULL DEFAULT '{}',
    playbook_markdown TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS batch_sweeps (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    capital_pen REAL NOT NULL,
    horizons_json TEXT NOT NULL,
    n_portfolios INTEGER NOT NULL,
    n_evaluations INTEGER NOT NULL,
    config_json TEXT NOT NULL,
    summary_json TEXT NOT NULL,
    summary_markdown TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_batch_sweeps_created_at
    ON batch_sweeps (created_at);

CREATE TABLE IF NOT EXISTS batch_sweep_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sweep_id INTEGER NOT NULL REFERENCES batch_sweeps(id),
    portfolio_id TEXT NOT NULL,
    family TEXT NOT NULL,
    horizon_days INTEGER NOT NULL,
    policy_compliant INTEGER NOT NULL,
    n_etfs INTEGER NOT NULL,
    rebalance_days INTEGER NOT NULL,
    weights_json TEXT NOT NULL,
    n_windows INTEGER NOT NULL,
    median_return_pen REAL NOT NULL,
    median_return_usd REAL NOT NULL,
    median_fx_contrib_pen REAL NOT NULL,
    median_cagr_usd REAL NOT NULL,
    median_calmar REAL NOT NULL,
    median_sortino REAL NOT NULL,
    p90_max_drawdown REAL NOT NULL,
    win_rate_vs_benchmark REAL NOT NULL,
    win_rate_vs_pen_cash REAL NOT NULL,
    median_total_cost_pct REAL NOT NULL,
    composite_score REAL NOT NULL,
    overall_rank INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_batch_sweep_results_sweep_horizon
    ON batch_sweep_results (sweep_id, horizon_days, overall_rank);

CREATE TABLE IF NOT EXISTS forward_cohorts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    source_sweep_id INTEGER REFERENCES batch_sweeps(id),
    start_date TEXT NOT NULL,
    capital_pen REAL NOT NULL,
    start_fx_pen_usd REAL NOT NULL,
    cost_config_json TEXT NOT NULL DEFAULT '{}',
    target_horizons_json TEXT NOT NULL DEFAULT '[30, 60, 90, 120]',
    status TEXT NOT NULL DEFAULT 'active'
);

CREATE TABLE IF NOT EXISTS forward_cohort_portfolios (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    cohort_id INTEGER NOT NULL REFERENCES forward_cohorts(id),
    portfolio_id TEXT NOT NULL,
    family TEXT NOT NULL,
    policy_compliant INTEGER NOT NULL,
    rebalance_days INTEGER NOT NULL DEFAULT 0,
    n_etfs INTEGER NOT NULL,
    weights_json TEXT NOT NULL,
    entry_prices_json TEXT NOT NULL,
    shares_json TEXT NOT NULL,
    entry_cost_usd REAL NOT NULL,
    entry_cost_pct REAL NOT NULL,
    initial_invested_usd REAL NOT NULL,
    backtest_ref_json TEXT NOT NULL DEFAULT '{}',
    UNIQUE(cohort_id, portfolio_id)
);

CREATE INDEX IF NOT EXISTS idx_forward_cohort_portfolios_cohort
    ON forward_cohort_portfolios (cohort_id, family, portfolio_id);

CREATE TABLE IF NOT EXISTS data_health_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    source_job TEXT NOT NULL,
    status TEXT NOT NULL,
    ticker TEXT NOT NULL DEFAULT '',
    details_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_data_health_log_timestamp
    ON data_health_log (timestamp);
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
        existing_cols = {
            str(r["name"])
            for r in conn.execute("PRAGMA table_info(paper_orders);").fetchall()
        }
        if "amount_usd" not in existing_cols:
            conn.execute("ALTER TABLE paper_orders ADD COLUMN amount_usd REAL;")
        if "fx_pen_usd" not in existing_cols:
            conn.execute("ALTER TABLE paper_orders ADD COLUMN fx_pen_usd REAL;")
        if "proposal_hash" not in existing_cols:
            conn.execute(
                "ALTER TABLE paper_orders ADD COLUMN proposal_hash TEXT NOT NULL DEFAULT '';"
            )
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
    amount_usd: float | None = None,
    fx_pen_usd: float | None = None,
    proposal_hash: str = "",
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
                amount_usd, fx_pen_usd, proposal_hash, broker_order_id, status, reason
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                float(amount_usd) if amount_usd is not None else None,
                float(fx_pen_usd) if fx_pen_usd is not None else None,
                proposal_hash.strip(),
                broker_order_id.strip(),
                status.strip(),
                reason.strip(),
            ),
        )
        return int(cursor.lastrowid)


def has_executed_proposal_hash(
    db_path: str | Path | None,
    proposal_hash: str,
) -> bool:
    """Devuelve True si el proposal_hash ya tuvo ejecución real/parcial previa en journal.db."""
    target = str(proposal_hash or "").strip()
    if not target:
        return False
    resolved = _resolve_journal_path(db_path)
    if not resolved.exists():
        return False
    excluded_order_statuses = (
        "blocked_policy",
        "blocked_gate",
        "blocked_duplicate",
        "rejected_broker",
        "cancelled",
        "apicancelled",
        "inactive",
        "rejected",
    )
    with _connect_journal(resolved, read_only=True) as conn:
        cols = {
            str(r["name"])
            for r in conn.execute("PRAGMA table_info(paper_orders);").fetchall()
        }
        if "proposal_hash" in cols:
            placeholders = ",".join("?" for _ in excluded_order_statuses)
            order_hit = conn.execute(
                f"""
                SELECT 1 FROM paper_orders
                WHERE dry_run = 0
                  AND proposal_hash = ?
                  AND lower(status) NOT IN ({placeholders})
                LIMIT 1
                """,
                (target, *excluded_order_statuses),
            ).fetchone()
            if order_hit is not None:
                return True

        dec_rows = conn.execute(
            """
            SELECT metrics_json FROM decisions
            WHERE status IN ('executed_paper', 'partial_paper')
            """
        ).fetchall()
        for row in dec_rows:
            try:
                metrics = json.loads(row["metrics_json"] or "{}")
            except Exception:
                continue
            if isinstance(metrics, dict) and str(metrics.get("proposal_hash", "")).strip() == target:
                return True
    return False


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
                   amount_usd, fx_pen_usd, broker_order_id, status, reason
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


def upsert_sector_playbook(
    db_path: str | Path | None = None,
    *,
    sector: str,
    last_as_of: str = "",
    review_count: int = 0,
    confirmed_count: int = 0,
    dominant_causes: dict[str, int] | None = None,
    dated_evidence_rules: list[str] | None = None,
    unconfirmed_hypotheses: list[str] | None = None,
    latest_metrics: dict[str, Any] | None = None,
    playbook_markdown: str,
    updated_at: datetime | None = None,
) -> str:
    """Inserta o actualiza de forma idempotente el Playbook resumido de un rubro."""
    norm_sector = sector.strip().lower()
    if not norm_sector:
        raise ValueError("sector no puede estar vacío.")

    resolved = init_journal_db(db_path)
    ts = _utc_iso(updated_at)
    with _connect_journal(resolved, read_only=False) as conn:
        conn.execute(
            """
            INSERT INTO sector_playbooks (
                sector, updated_at, last_as_of, review_count, confirmed_count,
                dominant_causes_json, dated_evidence_rules_json,
                unconfirmed_hypotheses_json, latest_metrics_json, playbook_markdown
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(sector) DO UPDATE SET
                updated_at = excluded.updated_at,
                last_as_of = excluded.last_as_of,
                review_count = excluded.review_count,
                confirmed_count = excluded.confirmed_count,
                dominant_causes_json = excluded.dominant_causes_json,
                dated_evidence_rules_json = excluded.dated_evidence_rules_json,
                unconfirmed_hypotheses_json = excluded.unconfirmed_hypotheses_json,
                latest_metrics_json = excluded.latest_metrics_json,
                playbook_markdown = excluded.playbook_markdown
            """,
            (
                norm_sector,
                ts,
                str(last_as_of or "")[:10],
                int(review_count),
                int(confirmed_count),
                json.dumps(dominant_causes or {}, ensure_ascii=False, sort_keys=True),
                json.dumps(dated_evidence_rules or [], ensure_ascii=False),
                json.dumps(unconfirmed_hypotheses or [], ensure_ascii=False),
                json.dumps(latest_metrics or {}, ensure_ascii=False, sort_keys=True),
                playbook_markdown.strip(),
            ),
        )
    return norm_sector


def _row_to_sector_playbook(r: sqlite3.Row) -> dict[str, Any]:
    return {
        "sector": r["sector"],
        "updated_at": r["updated_at"],
        "last_as_of": r["last_as_of"],
        "review_count": int(r["review_count"]),
        "confirmed_count": int(r["confirmed_count"]),
        "dominant_causes": json.loads(r["dominant_causes_json"] or "{}"),
        "dated_evidence_rules": json.loads(r["dated_evidence_rules_json"] or "[]"),
        "unconfirmed_hypotheses": json.loads(r["unconfirmed_hypotheses_json"] or "[]"),
        "latest_metrics": json.loads(r["latest_metrics_json"] or "{}"),
        "playbook_markdown": r["playbook_markdown"],
    }


def get_sector_playbook(
    db_path: str | Path | None,
    sector: str,
) -> dict[str, Any] | None:
    """Consulta el Playbook de un rubro en journal.db (:ro)."""
    resolved = _resolve_journal_path(db_path)
    if not resolved.exists():
        return None
    norm_sector = sector.strip().lower()
    if not norm_sector:
        return None
    with _connect_journal(resolved, read_only=True) as conn:
        has_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='sector_playbooks'"
        ).fetchone()
        if not has_table:
            return None
        row = conn.execute(
            "SELECT * FROM sector_playbooks WHERE sector = ?",
            (norm_sector,),
        ).fetchone()
    return _row_to_sector_playbook(row) if row is not None else None


def list_sector_playbooks(db_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Lista todos los Playbooks por rubro ordenados por actualización reciente."""
    resolved = _resolve_journal_path(db_path)
    if not resolved.exists():
        return []
    with _connect_journal(resolved, read_only=True) as conn:
        has_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='sector_playbooks'"
        ).fetchone()
        if not has_table:
            return []
        rows = conn.execute(
            "SELECT * FROM sector_playbooks ORDER BY updated_at DESC, sector ASC"
        ).fetchall()
    return [_row_to_sector_playbook(r) for r in rows]


def create_batch_sweep(
    db_path: str | Path | None = None,
    *,
    capital_pen: float,
    horizons: list[int] | tuple[int, ...],
    n_portfolios: int,
    n_evaluations: int,
    config: dict[str, Any],
    summary: dict[str, Any],
    summary_markdown: str,
    results: list[dict[str, Any]],
    created_at: datetime | None = None,
) -> int:
    """Persiste cabecera y resultados agregados de un barrido estratificado en una transacción."""
    resolved = init_journal_db(db_path)
    ts = _utc_iso(created_at)
    horizons_json = json.dumps([int(h) for h in horizons], ensure_ascii=False)
    config_json = json.dumps(config or {}, ensure_ascii=False, sort_keys=True)
    summary_json = json.dumps(summary or {}, ensure_ascii=False, sort_keys=True)

    with _connect_journal(resolved, read_only=False) as conn:
        cursor = conn.execute(
            """
            INSERT INTO batch_sweeps (
                created_at, capital_pen, horizons_json, n_portfolios, n_evaluations,
                config_json, summary_json, summary_markdown
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts,
                float(capital_pen),
                horizons_json,
                int(n_portfolios),
                int(n_evaluations),
                config_json,
                summary_json,
                summary_markdown.strip(),
            ),
        )
        sweep_id = int(cursor.lastrowid)
        if results:
            rows_payload = [
                (
                    sweep_id,
                    str(r["portfolio_id"]),
                    str(r["family"]),
                    int(r["horizon_days"]),
                    1 if bool(r["policy_compliant"]) else 0,
                    int(r["n_etfs"]),
                    int(r["rebalance_days"]),
                    json.dumps(r.get("weights") or {}, ensure_ascii=False, sort_keys=True),
                    int(r["n_windows"]),
                    float(r["median_return_pen"]),
                    float(r["median_return_usd"]),
                    float(r["median_fx_contrib_pen"]),
                    float(r["median_cagr_usd"]),
                    float(r["median_calmar"]),
                    float(r["median_sortino"]),
                    float(r["p90_max_drawdown"]),
                    float(r["win_rate_vs_benchmark"]),
                    float(r["win_rate_vs_pen_cash"]),
                    float(r["median_total_cost_pct"]),
                    float(r["composite_score"]),
                    int(r["overall_rank"]),
                )
                for r in results
            ]
            conn.executemany(
                """
                INSERT INTO batch_sweep_results (
                    sweep_id, portfolio_id, family, horizon_days, policy_compliant,
                    n_etfs, rebalance_days, weights_json, n_windows,
                    median_return_pen, median_return_usd, median_fx_contrib_pen,
                    median_cagr_usd, median_calmar, median_sortino,
                    p90_max_drawdown, win_rate_vs_benchmark, win_rate_vs_pen_cash,
                    median_total_cost_pct, composite_score, overall_rank
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows_payload,
            )
    return sweep_id


def _row_to_batch_sweep(r: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": int(r["id"]),
        "created_at": r["created_at"],
        "capital_pen": float(r["capital_pen"]),
        "horizons": json.loads(r["horizons_json"] or "[]"),
        "n_portfolios": int(r["n_portfolios"]),
        "n_evaluations": int(r["n_evaluations"]),
        "config": json.loads(r["config_json"] or "{}"),
        "summary": json.loads(r["summary_json"] or "{}"),
        "summary_markdown": r["summary_markdown"],
    }


def get_batch_sweep(db_path: str | Path | None, sweep_id: int) -> dict[str, Any] | None:
    """Consulta la cabecera y resumen de un barrido en journal.db (:ro)."""
    resolved = _resolve_journal_path(db_path)
    if not resolved.exists():
        return None
    with _connect_journal(resolved, read_only=True) as conn:
        has_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='batch_sweeps'"
        ).fetchone()
        if not has_table:
            return None
        row = conn.execute(
            "SELECT * FROM batch_sweeps WHERE id = ?",
            (int(sweep_id),),
        ).fetchone()
    return _row_to_batch_sweep(row) if row is not None else None


def list_batch_sweeps(db_path: str | Path | None = None, *, limit: int = 10) -> list[dict[str, Any]]:
    """Lista barridos registrados en journal.db (:ro)."""
    resolved = _resolve_journal_path(db_path)
    if not resolved.exists():
        return []
    with _connect_journal(resolved, read_only=True) as conn:
        has_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='batch_sweeps'"
        ).fetchone()
        if not has_table:
            return []
        rows = conn.execute(
            "SELECT * FROM batch_sweeps ORDER BY id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
    return [_row_to_batch_sweep(r) for r in rows]


def get_batch_sweep_results(
    db_path: str | Path | None,
    sweep_id: int,
    *,
    horizon_days: int | None = None,
    policy_compliant: bool | None = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Consulta resultados rankeados de un barrido en journal.db (:ro)."""
    resolved = _resolve_journal_path(db_path)
    if not resolved.exists():
        return []
    clauses = ["sweep_id = ?"]
    params: list[Any] = [int(sweep_id)]
    if horizon_days is not None:
        clauses.append("horizon_days = ?")
        params.append(int(horizon_days))
    if policy_compliant is not None:
        clauses.append("policy_compliant = ?")
        params.append(1 if policy_compliant else 0)
    where_sql = " AND ".join(clauses)
    params.append(int(limit))
    with _connect_journal(resolved, read_only=True) as conn:
        has_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='batch_sweep_results'"
        ).fetchone()
        if not has_table:
            return []
        rows = conn.execute(
            f"""
            SELECT * FROM batch_sweep_results
            WHERE {where_sql}
            ORDER BY horizon_days ASC, overall_rank ASC, id ASC
            LIMIT ?
            """,
            params,
        ).fetchall()
    return [
        {
            "id": int(r["id"]),
            "sweep_id": int(r["sweep_id"]),
            "portfolio_id": r["portfolio_id"],
            "family": r["family"],
            "horizon_days": int(r["horizon_days"]),
            "policy_compliant": bool(r["policy_compliant"]),
            "n_etfs": int(r["n_etfs"]),
            "rebalance_days": int(r["rebalance_days"]),
            "weights": json.loads(r["weights_json"] or "{}"),
            "n_windows": int(r["n_windows"]),
            "median_return_pen": float(r["median_return_pen"]),
            "median_return_usd": float(r["median_return_usd"]),
            "median_fx_contrib_pen": float(r["median_fx_contrib_pen"]),
            "median_cagr_usd": float(r["median_cagr_usd"]),
            "median_calmar": float(r["median_calmar"]),
            "median_sortino": float(r["median_sortino"]),
            "p90_max_drawdown": float(r["p90_max_drawdown"]),
            "win_rate_vs_benchmark": float(r["win_rate_vs_benchmark"]),
            "win_rate_vs_pen_cash": float(r["win_rate_vs_pen_cash"]),
            "median_total_cost_pct": float(r["median_total_cost_pct"]),
            "composite_score": float(r["composite_score"]),
            "overall_rank": int(r["overall_rank"]),
        }
        for r in rows
    ]


def create_forward_cohort(
    db_path: str | Path | None = None,
    *,
    name: str,
    source_sweep_id: int | None,
    start_date: str,
    capital_pen: float,
    start_fx_pen_usd: float,
    cost_config: dict[str, Any],
    portfolios: list[dict[str, Any]],
    target_horizons: Sequence[int] | tuple[int, ...] = (30, 60, 90, 120),
    created_at: datetime | None = None,
) -> tuple[int, bool]:
    """Crea una cohorte forward-test de forma idempotente por nombre."""
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("name de cohorte no puede estar vacío.")

    resolved = init_journal_db(db_path)
    ts = _utc_iso(created_at)
    horizons_json = json.dumps([int(h) for h in target_horizons], ensure_ascii=False)
    cost_json = json.dumps(cost_config or {}, ensure_ascii=False, sort_keys=True)

    with _connect_journal(resolved, read_only=False) as conn:
        existing = conn.execute(
            "SELECT id FROM forward_cohorts WHERE name = ?",
            (clean_name,),
        ).fetchone()
        if existing is not None:
            return int(existing["id"]), False

        cursor = conn.execute(
            """
            INSERT INTO forward_cohorts (
                name, created_at, source_sweep_id, start_date, capital_pen,
                start_fx_pen_usd, cost_config_json, target_horizons_json, status
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'active')
            """,
            (
                clean_name,
                ts,
                int(source_sweep_id) if source_sweep_id is not None else None,
                str(start_date)[:10],
                float(capital_pen),
                float(start_fx_pen_usd),
                cost_json,
                horizons_json,
            ),
        )
        cohort_id = int(cursor.lastrowid)
        if portfolios:
            rows_payload = [
                (
                    cohort_id,
                    str(p["portfolio_id"]),
                    str(p["family"]),
                    1 if bool(p["policy_compliant"]) else 0,
                    int(p.get("rebalance_days", 0)),
                    int(p["n_etfs"]),
                    json.dumps(p.get("weights") or {}, ensure_ascii=False, sort_keys=True),
                    json.dumps(p.get("entry_prices") or {}, ensure_ascii=False, sort_keys=True),
                    json.dumps(p.get("shares") or {}, ensure_ascii=False, sort_keys=True),
                    float(p["entry_cost_usd"]),
                    float(p["entry_cost_pct"]),
                    float(p["initial_invested_usd"]),
                    json.dumps(p.get("backtest_ref") or {}, ensure_ascii=False, sort_keys=True),
                )
                for p in portfolios
            ]
            conn.executemany(
                """
                INSERT INTO forward_cohort_portfolios (
                    cohort_id, portfolio_id, family, policy_compliant,
                    rebalance_days, n_etfs, weights_json, entry_prices_json,
                    shares_json, entry_cost_usd, entry_cost_pct,
                    initial_invested_usd, backtest_ref_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows_payload,
            )
    return cohort_id, True


def _row_to_forward_cohort_header(r: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": int(r["id"]),
        "name": r["name"],
        "created_at": r["created_at"],
        "source_sweep_id": int(r["source_sweep_id"]) if r["source_sweep_id"] is not None else None,
        "start_date": r["start_date"],
        "capital_pen": float(r["capital_pen"]),
        "start_fx_pen_usd": float(r["start_fx_pen_usd"]),
        "cost_config": json.loads(r["cost_config_json"] or "{}"),
        "target_horizons": json.loads(r["target_horizons_json"] or "[30, 60, 90, 120]"),
        "status": r["status"],
    }


def get_forward_cohort(
    db_path: str | Path | None,
    name: str,
) -> dict[str, Any] | None:
    """Consulta una cohorte forward-test y sus carteras en journal.db (:ro)."""
    resolved = _resolve_journal_path(db_path)
    if not resolved.exists():
        return None
    clean_name = name.strip()
    if not clean_name:
        return None
    with _connect_journal(resolved, read_only=True) as conn:
        has_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='forward_cohorts'"
        ).fetchone()
        if not has_table:
            return None
        row = conn.execute(
            "SELECT * FROM forward_cohorts WHERE name = ?",
            (clean_name,),
        ).fetchone()
        if row is None:
            return None
        cohort = _row_to_forward_cohort_header(row)
        p_rows = conn.execute(
            """
            SELECT * FROM forward_cohort_portfolios
            WHERE cohort_id = ?
            ORDER BY id ASC
            """,
            (cohort["id"],),
        ).fetchall()
    cohort["portfolios"] = [
        {
            "id": int(p["id"]),
            "cohort_id": int(p["cohort_id"]),
            "portfolio_id": p["portfolio_id"],
            "family": p["family"],
            "policy_compliant": bool(p["policy_compliant"]),
            "rebalance_days": int(p["rebalance_days"]),
            "n_etfs": int(p["n_etfs"]),
            "weights": json.loads(p["weights_json"] or "{}"),
            "entry_prices": json.loads(p["entry_prices_json"] or "{}"),
            "shares": json.loads(p["shares_json"] or "{}"),
            "entry_cost_usd": float(p["entry_cost_usd"]),
            "entry_cost_pct": float(p["entry_cost_pct"]),
            "initial_invested_usd": float(p["initial_invested_usd"]),
            "backtest_ref": json.loads(p["backtest_ref_json"] or "{}"),
        }
        for p in p_rows
    ]
    return cohort


def list_forward_cohorts(db_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Lista todas las cohortes forward-test registradas en journal.db (:ro)."""
    resolved = _resolve_journal_path(db_path)
    if not resolved.exists():
        return []
    with _connect_journal(resolved, read_only=True) as conn:
        has_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='forward_cohorts'"
        ).fetchone()
        if not has_table:
            return []
        rows = conn.execute(
            "SELECT * FROM forward_cohorts ORDER BY id DESC"
        ).fetchall()
    return [_row_to_forward_cohort_header(r) for r in rows]


def log_data_health_event(
    db_path: str | Path | None,
    *,
    source_job: str,
    status: str,
    ticker: str = "",
    details: dict[str, Any] | None = None,
    timestamp: datetime | None = None,
) -> int:
    """Registra eventos de salud de datos o divergencias de fuentes en journal.db."""
    resolved = init_journal_db(db_path)
    ts_iso = _utc_iso(timestamp)
    details_json = json.dumps(details or {}, ensure_ascii=False, sort_keys=True)
    with _connect_journal(resolved, read_only=False) as conn:
        cur = conn.execute(
            """
            INSERT INTO data_health_log (timestamp, source_job, status, ticker, details_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                ts_iso,
                str(source_job).strip(),
                str(status).strip().upper(),
                str(ticker or "").strip().upper(),
                details_json,
            ),
        )
        return int(cur.lastrowid)


def get_recent_data_health_logs(
    db_path: str | Path | None = None,
    *,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Consulta eventos recientes de data_health_log en journal.db (:ro)."""
    resolved = _resolve_journal_path(db_path)
    if not resolved.exists():
        return []
    with _connect_journal(resolved, read_only=True) as conn:
        has_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='data_health_log'"
        ).fetchone()
        if not has_table:
            return []
        rows = conn.execute(
            """
            SELECT id, timestamp, source_job, status, ticker, details_json
            FROM data_health_log
            ORDER BY id DESC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
    return [
        {
            "id": int(r["id"]),
            "timestamp": r["timestamp"],
            "source_job": r["source_job"],
            "status": r["status"],
            "ticker": r["ticker"],
            "details": json.loads(r["details_json"] or "{}"),
        }
        for r in rows
    ]
