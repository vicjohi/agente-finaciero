#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

if [ "$#" -lt 1 ]; then
  echo "Uso: $0 <daily|weekly> [--force] [--dry-run]" >&2
  exit 2
fi

MODE="$1"
shift

case "$MODE" in
  daily|weekly) ;;
  *)
    echo "Modo inválido: $MODE (usa daily o weekly)" >&2
    exit 2
    ;;
esac

FORCE=0
DRY_RUN=0
for arg in "$@"; do
  case "$arg" in
    --force) FORCE=1 ;;
    --dry-run) DRY_RUN=1 ;;
    *)
      echo "Uso: $0 <daily|weekly> [--force] [--dry-run]" >&2
      exit 2
      ;;
  esac
done

STATE_DIR="${FIN_AGENT_STATE_DIR:-$HOME/.local/state/fin-agent}"
LOG_DIR="$STATE_DIR/logs"
LOCK_FILE="$STATE_DIR/ops.lock"
DOCKER_WAIT_SECONDS="${DOCKER_WAIT_SECONDS:-180}"

mkdir -p "$STATE_DIR" "$LOG_DIR"

MONTH_STAMP="$(TZ=America/Lima date +%Y-%m)"
LOG_FILE="$LOG_DIR/${MODE}_${MONTH_STAMP}.log"

log_msg() {
  printf '[%s] [scheduled:%s] %s\n' "$(TZ=America/Lima date '+%Y-%m-%d %H:%M:%S %Z')" "$MODE" "$*"
}

read_marker() {
  local path="$1"
  if [ -f "$path" ]; then
    tr -d '[:space:]' < "$path"
  fi
}

wait_for_docker() {
  if [ "$DRY_RUN" -eq 1 ]; then
    if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
      log_msg "dry-run: docker_ready=true"
    else
      log_msg "dry-run: docker_ready=false"
    fi
    return 0
  fi

  local deadline=$((SECONDS + DOCKER_WAIT_SECONDS))
  while true; do
    if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
      return 0
    fi
    if [ "$SECONDS" -ge "$deadline" ]; then
      log_msg "ERROR: Docker Desktop no respondió después de ${DOCKER_WAIT_SECONDS}s."
      return 1
    fi
    log_msg "Esperando a Docker Desktop..."
    sleep 5
  done
}

run_main() {
  exec 9>"$LOCK_FILE"
  if ! flock -w 600 9; then
    log_msg "ERROR: no se pudo adquirir lock ($LOCK_FILE) en 600s."
    return 1
  fi

  local today iso_week daily_mark weekly_mark eodhd_mark
  today="$(TZ=America/Lima date +%F)"
  iso_week="$(TZ=America/Lima date +%G-W%V)"
  daily_mark="$STATE_DIR/last_daily_ok"
  weekly_mark="$STATE_DIR/last_weekly_ok"
  eodhd_mark="$STATE_DIR/last_eodhd_sync_date"

  local last_daily last_weekly last_eodhd
  last_daily="$(read_marker "$daily_mark")"
  last_weekly="$(read_marker "$weekly_mark")"
  last_eodhd="$(read_marker "$eodhd_mark")"

  wait_for_docker

  if [ "$MODE" = "daily" ]; then
    if [ "$FORCE" -eq 0 ] && [ "$last_daily" = "$today" ]; then
      log_msg "Omitido: daily ya se completó hoy ($today). Usa --force para re-ejecutar."
      return 0
    fi
    if [ "$FORCE" -eq 0 ] && [ "$last_eodhd" = "$today" ]; then
      log_msg "Cuota EODHD ya usada hoy ($today): ejecutando daily_ops.sh --skip-sync."
      if [ "$DRY_RUN" -eq 1 ]; then
        log_msg "dry-run: ./scripts/daily_ops.sh --skip-sync -> marcaría $daily_mark=$today"
        return 0
      fi
      ./scripts/daily_ops.sh --skip-sync
      printf '%s\n' "$today" > "$daily_mark"
      log_msg "OK (daily --skip-sync completado para $today)"
      return 0
    fi

    if [ "$DRY_RUN" -eq 1 ]; then
      log_msg "dry-run: ./scripts/daily_ops.sh -> marcaría $daily_mark=$today y $eodhd_mark=$today"
      return 0
    fi
    ./scripts/daily_ops.sh
    printf '%s\n' "$today" > "$daily_mark"
    printf '%s\n' "$today" > "$eodhd_mark"
    log_msg "OK (daily completo registrado para $today)"
    return 0
  fi

  # MODE = weekly
  if [ "$FORCE" -eq 0 ] && [ "$last_weekly" = "$iso_week" ]; then
    log_msg "Omitido: weekly ya se completó esta semana ($iso_week). Usa --force para re-ejecutar."
    return 0
  fi
  if [ "$FORCE" -eq 0 ] && [ "$last_eodhd" = "$today" ]; then
    log_msg "Cuota EODHD ya usada hoy ($today): ejecutando weekly_ops.sh --skip-sync."
    if [ "$DRY_RUN" -eq 1 ]; then
      log_msg "dry-run: ./scripts/weekly_ops.sh --skip-sync -> marcaría $weekly_mark=$iso_week"
      return 0
    fi
    ./scripts/weekly_ops.sh --skip-sync
    printf '%s\n' "$iso_week" > "$weekly_mark"
    log_msg "OK (weekly --skip-sync completado para $iso_week)"
    return 0
  fi

  if [ "$DRY_RUN" -eq 1 ]; then
    log_msg "dry-run: ./scripts/weekly_ops.sh -> marcaría $weekly_mark=$iso_week y $eodhd_mark=$today"
    return 0
  fi
  ./scripts/weekly_ops.sh
  printf '%s\n' "$iso_week" > "$weekly_mark"
  printf '%s\n' "$today" > "$eodhd_mark"
  log_msg "OK (weekly completo registrado para $iso_week)"
}

run_main 2>&1 | tee -a "$LOG_FILE"
