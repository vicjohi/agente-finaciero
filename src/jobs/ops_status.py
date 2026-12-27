"""Resumen determinista de salud operativa de fin-agent a partir de ops_alerts.jsonl.

Invariantes:
- 100% determinista en Python (sin llamadas LLM ni egress).
- Cero lectura de personal.db, .env ni secretos.
- Exit code 0 si estado saludable, 1 si degradado (errores consecutivos o brecha SLA).
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

DEFAULT_LOG_PATH = Path.home() / ".local" / "state" / "fin-agent" / "logs" / "ops_alerts.jsonl"
DEFAULT_DAILY_SLA_HOURS = 36.0
TRACKED_SCRIPTS = ("daily_ops.sh", "weekly_ops.sh", "backup_restore_drill.sh")


def _parse_iso_utc(raw: str) -> datetime | None:
    try:
        cleaned = raw.strip().replace("Z", "+00:00")
        dt = datetime.fromisoformat(cleaned)
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def load_ops_events(log_path: str | Path) -> list[dict[str, Any]]:
    path = Path(log_path)
    if not path.is_file():
        return []
    events: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "script" in obj and "status" in obj:
            events.append(obj)
    return events


def evaluate_ops_health(
    events: list[dict[str, Any]],
    *,
    now: datetime | None = None,
    daily_sla_hours: float = DEFAULT_DAILY_SLA_HOURS,
) -> dict[str, Any]:
    ref_now = now or datetime.now(timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=timezone.utc)

    by_script: dict[str, list[dict[str, Any]]] = {s: [] for s in TRACKED_SCRIPTS}
    for ev in events:
        script = str(ev.get("script", ""))
        by_script.setdefault(script, []).append(ev)

    scripts_summary: dict[str, dict[str, Any]] = {}
    alerts: list[str] = []

    for script, rows in sorted(by_script.items()):
        total = len(rows)
        ok_rows = [r for r in rows if r.get("status") == "ok"]
        err_rows = [r for r in rows if r.get("status") != "ok"]

        consecutive_errors = 0
        for r in reversed(rows):
            if r.get("status") != "ok":
                consecutive_errors += 1
            else:
                break

        last_ok_ts = str(ok_rows[-1].get("ts")) if ok_rows else None
        last_status = str(rows[-1].get("status")) if rows else "never_run"
        error_rate = round(len(err_rows) / total, 4) if total > 0 else 0.0

        scripts_summary[script] = {
            "total_events": total,
            "ok_count": len(ok_rows),
            "error_count": len(err_rows),
            "error_rate": error_rate,
            "consecutive_errors": consecutive_errors,
            "last_status": last_status,
            "last_ok_ts": last_ok_ts,
        }

        if consecutive_errors >= 2:
            alerts.append(f"{script}: {consecutive_errors} errores consecutivos")

        if script == "daily_ops.sh":
            if last_ok_ts is None:
                alerts.append("daily_ops.sh: sin ejecuciones OK registradas")
            else:
                parsed = _parse_iso_utc(last_ok_ts)
                if parsed is not None and (ref_now - parsed) > timedelta(hours=daily_sla_hours):
                    hours_ago = round((ref_now - parsed).total_seconds() / 3600.0, 1)
                    alerts.append(
                        f"daily_ops.sh: brecha SLA ({hours_ago}h > {daily_sla_hours}h desde último OK)"
                    )

    healthy = len(alerts) == 0
    return {
        "healthy": healthy,
        "evaluated_at": ref_now.isoformat(),
        "total_events": len(events),
        "alerts": alerts,
        "scripts": scripts_summary,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evalúa salud determinista de scripts operativos a partir de ops_alerts.jsonl."
    )
    parser.add_argument(
        "--log-path",
        default=os.getenv("FIN_AGENT_OPS_ALERT_LOG", str(DEFAULT_LOG_PATH)),
        help="Ruta al archivo ops_alerts.jsonl.",
    )
    parser.add_argument(
        "--daily-sla-hours",
        type=float,
        default=DEFAULT_DAILY_SLA_HOURS,
        help="Ventana máxima en horas sin daily_ops.sh OK (por defecto 36h).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    events = load_ops_events(args.log_path)
    report = evaluate_ops_health(events, daily_sla_hours=args.daily_sla_hours)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["healthy"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
