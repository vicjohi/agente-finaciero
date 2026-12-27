#!/usr/bin/env bash
# Librería compartida de observabilidad y alertas deterministas para scripts operativos de fin-agent.
# Invariante de privacidad: jamás registra valores de .env, secretos, PII ni contenido de personal.db.

OPS_STATE_DIR="${FIN_AGENT_STATE_DIR:-$HOME/.local/state/fin-agent}"
OPS_ALERT_LOG="${OPS_STATE_DIR}/logs/ops_alerts.jsonl"
OPS_START_EPOCH="$(date +%s)"
OPS_CURRENT_STEP="init"
OPS_SCRIPT_NAME="${OPS_SCRIPT_NAME:-$(basename "$0")}"

ops_init_logging() {
  mkdir -p "${OPS_STATE_DIR}/logs"
}

ops_set_step() {
  OPS_CURRENT_STEP="$1"
}

ops_emit_event() {
  local status="$1"
  local exit_code="$2"
  local step="$3"
  local duration_s=$(( $(date +%s) - OPS_START_EPOCH ))
  local ts
  ts="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
  ops_init_logging
  printf '{"ts":"%s","script":"%s","step":"%s","status":"%s","exit_code":%d,"duration_s":%d}\n' \
    "$ts" "$OPS_SCRIPT_NAME" "$step" "$status" "$exit_code" "$duration_s" >> "$OPS_ALERT_LOG"
}

ops_on_error() {
  local exit_code="$1"
  local line_no="$2"
  local step="${OPS_CURRENT_STEP:-unknown}"
  echo "[OPS_ALERT] script=${OPS_SCRIPT_NAME} step=${step} line=${line_no} exit_code=${exit_code}" >&2
  ops_emit_event "error" "$exit_code" "${step}:L${line_no}" || true
}

ops_install_error_trap() {
  trap 'ops_on_error $? $LINENO' ERR
}
