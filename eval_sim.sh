#!/usr/bin/env bash
set -euo pipefail
SIM_ID="${1:-3}"
docker compose --profile sync run --rm sync python -m src.jobs.sync_market_multi --period 1mo
docker compose run --rm agent python -m src.jobs.sim_lab evaluate --id "$SIM_ID"
