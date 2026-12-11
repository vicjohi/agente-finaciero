"""Monitor continuo (:ro, bajo consumo RAM) de frescura, liquidez y banda ±5%."""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from datetime import date
from pathlib import Path
from typing import Any, Callable, Sequence

from dotenv import load_dotenv

from src.db.schema import (
    connect_sqlite,
    resolve_market_db_path,
    resolve_personal_db_path,
)
from src.engine.fx import today_lima
from src.engine.validator import (
    DEFAULT_OBJECTIVE_PATH,
    DEFAULT_POLICY_PATH,
    compute_effective_liquidity_base,
    load_policy,
    load_target_portfolio,
)
from src.jobs.data_health import DEFAULT_DECISION_PATH, DEFAULT_RUBROS_PATH, check_data_health


def send_telegram_alert(
    message: str,
    *,
    bot_token: str | None = None,
    chat_id: str | None = None,
    http_post: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
    timeout: int = 15,
) -> bool:
    """Envía una alerta resumida (sin montos absolutos) a Telegram si está configurado."""
    token = (bot_token if bot_token is not None else os.getenv("TELEGRAM_BOT_TOKEN", "")).strip()
    target_chat = (chat_id if chat_id is not None else os.getenv("TELEGRAM_CHAT_ID", "")).strip()
    if not token or not target_chat:
        return False

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": target_chat,
        "text": message,
        "disable_web_page_preview": True,
    }
    if http_post is not None:
        resp = http_post(url, payload)
        return bool((resp or {}).get("ok", True))

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8") or "{}")
    return bool(data.get("ok", False))


def run_watch_cycle(
    *,
    personal_db: str | Path | None = None,
    market_db: str | Path | None = None,
    policy_path: str | Path | None = None,
    objetivo_path: str | Path | None = None,
    decision_path: str | Path | None = None,
    rubros_path: str | Path | None = None,
    include_research: bool = False,
    as_of: str | date | None = None,
) -> dict[str, Any]:
    """Ejecuta un ciclo :ro verificando salud de datos, colchón de liquidez y banda ±5%."""
    load_dotenv()
    resolved_policy_path = Path(policy_path or DEFAULT_POLICY_PATH)
    policy = load_policy(resolved_policy_path)
    targets = load_target_portfolio(objetivo_path or DEFAULT_OBJECTIVE_PATH, policy=policy)

    resolved_market = resolve_market_db_path(market_db)
    resolved_personal = resolve_personal_db_path(personal_db)
    ref_date = (
        as_of.isoformat()
        if isinstance(as_of, date)
        else (str(as_of)[:10] if as_of else today_lima().isoformat())
    )

    alerts: list[dict[str, Any]] = []
    health_summary: dict[str, Any] | None = None

    if resolved_market.is_file():
        health = check_data_health(
            market_db=resolved_market,
            decision_path=decision_path or DEFAULT_DECISION_PATH,
            policy_path=resolved_policy_path,
            rubros_path=rubros_path or DEFAULT_RUBROS_PATH,
            include_research=include_research,
            as_of=ref_date,
        )
        health_summary = {
            "healthy": health["healthy"],
            "stale_or_missing": list(health["stale_or_missing"]),
            "tickers_checked": len(health["tickers"]),
        }
        if not health["healthy"]:
            alerts.append(
                {
                    "code": "DATA_STALE_OR_MISSING",
                    "severity": "WARN",
                    "message": (
                        "Series vencidas o faltantes en market.db: "
                        + ", ".join(health["stale_or_missing"][:10])
                    ),
                }
            )
    else:
        alerts.append(
            {
                "code": "MARKET_DB_MISSING",
                "severity": "ERROR",
                "message": f"No existe market.db en '{resolved_market}'.",
            }
        )

    banda = float(policy.get("banda_rebalanceo", 0.05))
    min_liq_months = float(policy.get("liquidez_meses_gasto", 6.0))
    liquidity_months: float | None = None
    max_drift = 0.0

    if resolved_personal.is_file():
        with connect_sqlite(resolved_personal, read_only=True) as conn:
            liq_row = conn.execute(
                """
                SELECT liquidez_efectivo_base, liquidez_etf_base,
                       gasto_mensual_promedio_base, meses_liquidez
                FROM v_liquidez_meses
                """
            ).fetchone()
            pos_rows = conn.execute(
                """
                SELECT ticker, bloque, valor_mercado_base
                FROM v_posiciones
                """
            ).fetchall()

        if liq_row is not None:
            eff_liq = compute_effective_liquidity_base(
                float(liq_row["liquidez_efectivo_base"] or 0.0),
                float(liq_row["liquidez_etf_base"] or 0.0),
                policy,
            )
            monthly_exp = float(liq_row["gasto_mensual_promedio_base"] or 0.0)
            liquidity_months = (
                eff_liq / monthly_exp if monthly_exp > 0 else float(liq_row["meses_liquidez"] or 0.0)
            )
            if liquidity_months < min_liq_months:
                alerts.append(
                    {
                        "code": "LIQUIDITY_BELOW_MIN",
                        "severity": "WARN",
                        "actual": round(liquidity_months, 2),
                        "limit": min_liq_months,
                        "message": (
                            f"Liquidez ajustada ({liquidity_months:.2f} meses) bajo el mínimo "
                            f"de {min_liq_months:.0f} meses."
                        ),
                    }
                )

        invested: dict[str, float] = {}
        for row in pos_rows:
            if str(row["bloque"]) in {"nucleo", "satelites"}:
                t = str(row["ticker"]).upper()
                invested[t] = invested.get(t, 0.0) + float(row["valor_mercado_base"] or 0.0)

        total_inv = sum(invested.values())
        if total_inv > 0:
            for ticker in sorted(set(invested.keys()) | set(targets.keys())):
                cur_w = invested.get(ticker, 0.0) / total_inv
                tgt_w = float(targets.get(ticker, 0.0))
                drift = abs(cur_w - tgt_w)
                if drift > max_drift:
                    max_drift = drift
                if drift > banda + 1e-9:
                    alerts.append(
                        {
                            "code": "BAND_BREACH",
                            "severity": "WARN",
                            "ticker": ticker,
                            "actual": round(cur_w, 4),
                            "target": round(tgt_w, 4),
                            "drift": round(drift, 4),
                            "message": (
                                f"{ticker}: peso actual {cur_w:.2%} vs objetivo {tgt_w:.2%} "
                                f"(desviación {drift:.2%} > ±{banda:.0%})."
                            ),
                        }
                    )
    else:
        alerts.append(
            {
                "code": "PERSONAL_DB_MISSING",
                "severity": "INFO",
                "message": f"personal.db aún no existe en '{resolved_personal}'.",
            }
        )

    ok = len(alerts) == 0
    lines = [
        f"[watcher] as_of={ref_date} ok={ok} alerts={len(alerts)} "
        f"liq_meses={f'{liquidity_months:.2f}' if liquidity_months is not None else 'N/D'} "
        f"max_drift={max_drift:.2%}"
    ]
    for alert in alerts:
        lines.append(f"  - [{alert['severity']}] {alert['code']}: {alert['message']}")

    return {
        "as_of": ref_date,
        "ok": ok,
        "liquidity_months": round(liquidity_months, 4) if liquidity_months is not None else None,
        "max_drift": round(max_drift, 6),
        "health": health_summary,
        "alerts": alerts,
        "summary_text": "\n".join(lines),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Monitor continuo :ro de salud de datos, liquidez y bandas de rebalanceo."
    )
    parser.add_argument("--once", action="store_true", help="Ejecuta un único ciclo y termina.")
    parser.add_argument(
        "--interval-seconds",
        type=int,
        default=3600,
        help="Segundos entre ciclos en modo continuo (default: 3600).",
    )
    parser.add_argument(
        "--notify-telegram",
        action="store_true",
        help="Envía resumen por Telegram si hay alertas y TELEGRAM_BOT_TOKEN/CHAT_ID están definidos.",
    )
    parser.add_argument(
        "--fail-on-alert",
        action="store_true",
        help="Con --once, devuelve código de salida 2 si existen alertas.",
    )
    parser.add_argument(
        "--include-research",
        action="store_true",
        help="Incluye los ETFs de investigación de config/rubros.yaml en check_data_health.",
    )
    parser.add_argument("--personal-db", default=None)
    parser.add_argument("--market-db", default=None)
    parser.add_argument("--policy", default=str(DEFAULT_POLICY_PATH))
    parser.add_argument("--objetivo", default=str(DEFAULT_OBJECTIVE_PATH))
    parser.add_argument("--decision", default=str(DEFAULT_DECISION_PATH))
    parser.add_argument("--rubros", default=str(DEFAULT_RUBROS_PATH))
    parser.add_argument("--as-of", default=None, help="Fecha de corte YYYY-MM-DD.")
    parser.add_argument("--format", choices=["table", "json"], default="table")
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    telegram_sender: Callable[[str], bool] | None = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    while True:
        report = run_watch_cycle(
            personal_db=args.personal_db,
            market_db=args.market_db,
            policy_path=args.policy,
            objetivo_path=args.objetivo,
            decision_path=args.decision,
            rubros_path=args.rubros,
            include_research=args.include_research,
            as_of=args.as_of,
        )
        if args.format == "json":
            print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        else:
            print(report["summary_text"], flush=True)

        if args.notify_telegram and report["alerts"]:
            if telegram_sender is not None:
                telegram_sender(report["summary_text"])
            else:
                send_telegram_alert(report["summary_text"])

        if args.once:
            return 2 if (args.fail_on_alert and report["alerts"]) else 0

        time.sleep(max(1, int(args.interval_seconds)))


if __name__ == "__main__":
    raise SystemExit(main())
