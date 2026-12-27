#!/usr/bin/env bash
set -euo pipefail

# Simulacro determinista de respaldo y restauración cifrada (age/pyrage) 100% dentro de Docker
# usando bases SQLite sintéticas temporales. Jamás accede a personal.db, .env ni /backups reales.

cd "$(dirname "$0")/.."

OPS_SCRIPT_NAME="backup_restore_drill.sh"
# shellcheck source=scripts/ops_alert_lib.sh
source "./scripts/ops_alert_lib.sh"
ops_install_error_trap

ops_set_step "bash_syntax_check"
bash -n scripts/ops_alert_lib.sh scripts/daily_ops.sh scripts/weekly_ops.sh scripts/backup_restore_drill.sh scripts/run_scheduled_ops.sh

ops_set_step "docker_restore_drill"
echo "[restore_drill] Ejecutando simulacro sintético de backup+restore age en Docker..."
docker compose run --rm --no-deps test pytest tests/test_ops_hardening_and_restore_drill.py -q

ops_emit_event "ok" 0 "restore_drill_ok"
echo "[restore_drill] OK"
