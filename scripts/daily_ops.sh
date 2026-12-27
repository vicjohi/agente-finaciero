#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

OPS_SCRIPT_NAME="daily_ops.sh"
# shellcheck source=scripts/ops_alert_lib.sh
source "./scripts/ops_alert_lib.sh"
ops_install_error_trap

SKIP_SYNC=0
for arg in "$@"; do
  case "$arg" in
    --skip-sync) SKIP_SYNC=1 ;;
    *)
      echo "Uso: $0 [--skip-sync]" >&2
      exit 2
      ;;
  esac
done

if [ "$SKIP_SYNC" -eq 0 ]; then
  ops_set_step "1/3_sync_market_multi"
  echo "[daily_ops] 1/3 sync_market_multi (--period 5d)"
  docker compose --profile sync run --rm sync python -m src.jobs.sync_market_multi --period 5d
else
  echo "[daily_ops] 1/3 sync_market_multi omitido (--skip-sync)"
fi

ops_set_step "2/3_data_health"
echo "[daily_ops] 2/3 data_health (--include-research)"
docker compose --profile agent run --rm --no-deps agent python -m src.jobs.data_health --include-research --journal-db /data/state/journal.db

ops_set_step "3/3_watcher"
echo "[daily_ops] 3/3 watcher (--once --include-research --notify-telegram)"
docker compose --profile always-on run --rm watcher python -m src.jobs.watcher --once --include-research --notify-telegram

ops_emit_event "ok" 0 "completed"
echo "[daily_ops] OK"
