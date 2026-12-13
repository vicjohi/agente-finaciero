#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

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
  echo "[daily_ops] 1/3 sync_market_multi (--period 5d)"
  docker compose --profile sync run --rm sync python -m src.jobs.sync_market_multi --period 5d
else
  echo "[daily_ops] 1/3 sync_market_multi omitido (--skip-sync)"
fi

echo "[daily_ops] 2/3 data_health (--include-research)"
docker compose --profile agent run --rm --no-deps agent python -m src.jobs.data_health --include-research --journal-db /data/state/journal.db

echo "[daily_ops] 3/3 watcher (--once --include-research --notify-telegram)"
docker compose --profile always-on run --rm watcher python -m src.jobs.watcher --once --include-research --notify-telegram

echo "[daily_ops] OK"
