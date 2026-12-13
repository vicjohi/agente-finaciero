#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

KEEP_TIMESCALE=0
SKIP_SYNC=0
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
  echo "[weekly_ops] 1/5 sync_market_multi (--period 1mo)"
  docker compose --profile sync run --rm sync python -m src.jobs.sync_market_multi --period 1mo
else
  echo "[weekly_ops] 1/5 sync_market_multi omitido (--skip-sync)"
fi

echo "[weekly_ops] 2/5 data_health (--include-research)"
docker compose --profile agent run --rm --no-deps agent python -m src.jobs.data_health --include-research --journal-db /data/state/journal.db

echo "[weekly_ops] 3/5 backup (--keep 14)"
docker compose --profile backup run --rm backup python -m src.jobs.backup --keep 14

echo "[weekly_ops] 4/5 timescaledb + sync_timescale (--compute-crowd)"
docker compose --profile analytics up -d --wait timescaledb
docker compose --profile analytics run --rm analytics-sync python -m src.jobs.sync_timescale --compute-crowd

if [ "$KEEP_TIMESCALE" -eq 0 ]; then
  echo "[weekly_ops] 5/5 stop timescaledb (usa --keep-timescale para dejarlo activo)"
  docker compose --profile analytics stop timescaledb
else
  echo "[weekly_ops] 5/5 timescaledb se mantiene activo (--keep-timescale)"
fi

echo "[weekly_ops] OK"
