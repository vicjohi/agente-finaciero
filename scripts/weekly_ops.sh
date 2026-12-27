#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

OPS_SCRIPT_NAME="weekly_ops.sh"
# shellcheck source=scripts/ops_alert_lib.sh
source "./scripts/ops_alert_lib.sh"
ops_install_error_trap

KEEP_TIMESCALE=0
SKIP_SYNC=0
TIMESCALE_STARTED=0

cleanup_timescale_on_exit() {
  if [ "$TIMESCALE_STARTED" -eq 1 ] && [ "$KEEP_TIMESCALE" -eq 0 ]; then
    docker compose --profile analytics stop timescaledb >/dev/null 2>&1 || true
  fi
}
trap cleanup_timescale_on_exit EXIT

for arg in "$@"; do
  case "$arg" in
    --keep-timescale) KEEP_TIMESCALE=1 ;;
    --skip-sync) SKIP_SYNC=1 ;;
    *)
      echo "Uso: $0 [--skip-sync] [--keep-timescale]" >&2
      exit 2
      ;;
  esac
done

if [ "$SKIP_SYNC" -eq 0 ]; then
  ops_set_step "1/5_sync_market_multi"
  echo "[weekly_ops] 1/5 sync_market_multi (--period 1mo)"
  docker compose --profile sync run --rm sync python -m src.jobs.sync_market_multi --period 1mo
else
  echo "[weekly_ops] 1/5 sync_market_multi omitido (--skip-sync)"
fi

ops_set_step "2/5_data_health"
echo "[weekly_ops] 2/5 data_health (--include-research)"
docker compose --profile agent run --rm --no-deps agent python -m src.jobs.data_health --include-research --journal-db /data/state/journal.db

ops_set_step "3/5_backup"
echo "[weekly_ops] 3/5 backup (--keep 14)"
docker compose --profile backup run --rm backup python -m src.jobs.backup --keep 14

ops_set_step "4/5_timescaledb_sync"
echo "[weekly_ops] 4/5 timescaledb + sync_timescale (--compute-crowd)"
docker compose --profile analytics up -d --wait timescaledb
TIMESCALE_STARTED=1
docker compose --profile analytics run --rm analytics-sync python -m src.jobs.sync_timescale --compute-crowd

if [ "$KEEP_TIMESCALE" -eq 0 ]; then
  ops_set_step "5/5_stop_timescaledb"
  echo "[weekly_ops] 5/5 stop timescaledb (usa --keep-timescale para dejarlo activo)"
  docker compose --profile analytics stop timescaledb
  TIMESCALE_STARTED=0
else
  echo "[weekly_ops] 5/5 timescaledb se mantiene activo (--keep-timescale)"
fi

ops_emit_event "ok" 0 "completed"
echo "[weekly_ops] OK"
