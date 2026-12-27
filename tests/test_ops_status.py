"""Pruebas unitarias deterministas para src/jobs/ops_status.py."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.jobs.ops_status import evaluate_ops_health, load_ops_events, main


def test_ops_status_healthy_when_daily_ok_within_sla(tmp_path: Path) -> None:
    now = datetime(2026, 12, 27, 22, 0, tzinfo=timezone.utc)
    log_file = tmp_path / "ops_alerts.jsonl"
    rows = [
        {"ts": (now - timedelta(hours=6)).isoformat(), "script": "daily_ops.sh", "step": "completed", "status": "ok", "exit_code": 0, "duration_s": 42},
        {"ts": (now - timedelta(days=2)).isoformat(), "script": "weekly_ops.sh", "step": "completed", "status": "ok", "exit_code": 0, "duration_s": 120},
        {"ts": (now - timedelta(hours=1)).isoformat(), "script": "backup_restore_drill.sh", "step": "restore_drill_ok", "status": "ok", "exit_code": 0, "duration_s": 8},
    ]
    log_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    events = load_ops_events(log_file)
    report = evaluate_ops_health(events, now=now, daily_sla_hours=36.0)
    assert report["healthy"] is True
    assert report["alerts"] == []
    assert report["scripts"]["daily_ops.sh"]["ok_count"] == 1
    assert report["scripts"]["daily_ops.sh"]["consecutive_errors"] == 0


def test_ops_status_detects_sla_breach_and_consecutive_errors(tmp_path: Path) -> None:
    now = datetime(2026, 12, 27, 22, 0, tzinfo=timezone.utc)
    log_file = tmp_path / "ops_alerts.jsonl"
    rows = [
        {"ts": (now - timedelta(hours=48)).isoformat(), "script": "daily_ops.sh", "step": "completed", "status": "ok", "exit_code": 0, "duration_s": 40},
        {"ts": (now - timedelta(hours=12)).isoformat(), "script": "daily_ops.sh", "step": "2/3_data_health:L30", "status": "error", "exit_code": 1, "duration_s": 5},
        {"ts": (now - timedelta(hours=2)).isoformat(), "script": "daily_ops.sh", "step": "2/3_data_health:L30", "status": "error", "exit_code": 1, "duration_s": 4},
        "not-valid-json-ignored",
    ]
    log_file.write_text(
        "\n".join(r if isinstance(r, str) else json.dumps(r) for r in rows) + "\n",
        encoding="utf-8",
    )

    events = load_ops_events(log_file)
    report = evaluate_ops_health(events, now=now, daily_sla_hours=36.0)
    assert report["healthy"] is False
    assert report["scripts"]["daily_ops.sh"]["consecutive_errors"] == 2
    assert any("errores consecutivos" in a for a in report["alerts"])
    assert any("brecha SLA" in a for a in report["alerts"])

    # CLI devuelve exit code 1 en estado degradado
    assert main(["--log-path", str(log_file), "--daily-sla-hours", "36"]) == 1
