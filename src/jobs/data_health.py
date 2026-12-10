"""Monitor diario determinista de frescura de market.db (:ro) frente a config/decision.yaml."""

from __future__ import annotations

import argparse
import json
from datetime import date, datetime
from pathlib import Path
from typing import Any, Sequence
from zoneinfo import ZoneInfo

import numpy as np
import yaml

from src.db.journal import log_data_health_event
from src.db.schema import connect_sqlite, resolve_market_db_path
from src.engine.validator import DEFAULT_POLICY_PATH, load_policy

DEFAULT_DECISION_PATH = Path("config/decision.yaml")
DEFAULT_RUBROS_PATH = Path("config/rubros.yaml")
DEFAULT_TIMEZONE = "America/Lima"


def _load_decision_thresholds(decision_path: str | Path | None = None) -> dict[str, int]:
    path = Path(decision_path or DEFAULT_DECISION_PATH)
    if not path.is_file():
        return {"precios": 5, "fx": 5}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    antig = data.get("max_antiguedad_dias") or {}
    return {
        "precios": int(antig.get("precios", 5)),
        "fx": int(antig.get("fx", 5)),
    }


def _age_metrics(last_date_str: str | None, ref_date: date) -> tuple[int | None, int | None]:
    if not last_date_str:
        return None, None
    last_d = date.fromisoformat(str(last_date_str)[:10])
    cal_days = (ref_date - last_d).days
    if last_d >= ref_date:
        bus_days = 0
    else:
        bus_days = int(np.busday_count(last_d.isoformat(), ref_date.isoformat()))
    return cal_days, bus_days


def check_data_health(
    *,
    market_db: str | Path | None = None,
    decision_path: str | Path | None = None,
    policy_path: str | Path | None = None,
    rubros_path: str | Path | None = None,
    journal_db: str | Path | None = None,
    include_research: bool = False,
    as_of: str | None = None,
    tickers: list[str] | None = None,
    fx_pairs: list[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Audita en :ro la frescura de precios y FX en market.db contra config/decision.yaml."""
    resolved_db = resolve_market_db_path(market_db)
    if not resolved_db.is_file():
        raise FileNotFoundError(f"No existe market.db en '{resolved_db}'.")

    thresholds = _load_decision_thresholds(decision_path)
    policy = load_policy(policy_path or DEFAULT_POLICY_PATH)
    ref_date = (
        date.fromisoformat(str(as_of)[:10])
        if as_of
        else datetime.now(ZoneInfo(DEFAULT_TIMEZONE)).date()
    )
    ref_iso = ref_date.isoformat()

    if tickers is not None:
        req_tickers = [str(t).strip().upper() for t in tickers if str(t).strip()]
    else:
        base_tickers = [str(etf["ticker"]).upper() for etf in policy.get("universo_etfs", [])]
        seen = set(base_tickers)
        req_tickers = list(base_tickers)
        if include_research:
            r_path = Path(rubros_path or DEFAULT_RUBROS_PATH)
            if r_path.is_file():
                cat = yaml.safe_load(r_path.read_text(encoding="utf-8")) or {}
                for meta in (cat.get("rubros") or {}).values():
                    if isinstance(meta, dict):
                        for raw_t in meta.get("etfs_investigacion") or []:
                            tu = str(raw_t).strip().upper()
                            if tu and tu not in seen:
                                seen.add(tu)
                                req_tickers.append(tu)

    if fx_pairs is not None:
        req_fx = [(b.upper(), q.upper()) for b, q in fx_pairs]
    else:
        moneda_base = str(policy.get("moneda_base", "PEN")).upper()
        req_fx = [("PEN", "USD")] if moneda_base == "PEN" else []

    ticker_reports: list[dict[str, Any]] = []
    fx_reports: list[dict[str, Any]] = []
    stale_or_missing: list[str] = []

    with connect_sqlite(resolved_db, read_only=True) as conn:
        for ticker in req_tickers:
            row = conn.execute(
                """
                SELECT date, source
                FROM prices_daily
                WHERE ticker = ? AND date <= ?
                ORDER BY date DESC
                LIMIT 1
                """,
                (ticker, ref_iso),
            ).fetchone()
            last_date = str(row["date"])[:10] if row else None
            source = str(row["source"]) if row else None
            cal_age, bus_age = _age_metrics(last_date, ref_date)

            if last_date is None or cal_age is None:
                status = "MISSING"
                stale_or_missing.append(f"ticker:{ticker}:MISSING")
            elif cal_age > thresholds["precios"]:
                status = "STALE"
                stale_or_missing.append(f"ticker:{ticker}:STALE({cal_age}d)")
            else:
                status = "OK"

            ticker_reports.append(
                {
                    "ticker": ticker,
                    "last_date": last_date,
                    "source": source,
                    "calendar_days_old": cal_age,
                    "business_days_old": bus_age,
                    "max_days": thresholds["precios"],
                    "status": status,
                }
            )

        for base_ccy, quote_ccy in req_fx:
            pair_label = f"{base_ccy}/{quote_ccy}"
            row = conn.execute(
                """
                SELECT date, source
                FROM fx_rates
                WHERE ((base_currency = ? AND quote_currency = ?)
                    OR (base_currency = ? AND quote_currency = ?))
                  AND date <= ?
                ORDER BY date DESC
                LIMIT 1
                """,
                (base_ccy, quote_ccy, quote_ccy, base_ccy, ref_iso),
            ).fetchone()
            last_date = str(row["date"])[:10] if row else None
            source = str(row["source"]) if row else None
            cal_age, bus_age = _age_metrics(last_date, ref_date)

            if last_date is None or cal_age is None:
                status = "MISSING"
                stale_or_missing.append(f"fx:{pair_label}:MISSING")
            elif cal_age > thresholds["fx"]:
                status = "STALE"
                stale_or_missing.append(f"fx:{pair_label}:STALE({cal_age}d)")
            else:
                status = "OK"

            fx_reports.append(
                {
                    "pair": pair_label,
                    "last_date": last_date,
                    "source": source,
                    "calendar_days_old": cal_age,
                    "business_days_old": bus_age,
                    "max_days": thresholds["fx"],
                    "status": status,
                }
            )

    report = {
        "healthy": len(stale_or_missing) == 0,
        "as_of": ref_iso,
        "thresholds": thresholds,
        "tickers": ticker_reports,
        "fx": fx_reports,
        "stale_or_missing": stale_or_missing,
    }
    if journal_db is not None:
        log_data_health_event(
            journal_db,
            source_job="data_health",
            status="OK" if report["healthy"] else "UNHEALTHY",
            ticker="",
            details={
                "as_of": ref_iso,
                "tickers_checked": len(ticker_reports),
                "fx_checked": len(fx_reports),
                "stale_or_missing": stale_or_missing,
            },
        )
    return report


def render_data_health_table(report: dict[str, Any]) -> str:
    """Renderiza el reporte de frescura de datos para consola."""
    lines = [
        f"DATA HEALTH (as_of={report['as_of']}) | healthy={report['healthy']} "
        f"| max_precios={report['thresholds']['precios']}d | max_fx={report['thresholds']['fx']}d",
        "",
        "Ticker   | LastDate   | Source   | CalDays | BusDays | Status",
        "---------+------------+----------+---------+---------+--------",
    ]
    for item in report["tickers"]:
        lines.append(
            f"{str(item['ticker']).ljust(8)} | "
            f"{str(item['last_date'] or '-').ljust(10)} | "
            f"{str(item['source'] or '-').ljust(8)} | "
            f"{str(item['calendar_days_old'] if item['calendar_days_old'] is not None else '-').rjust(7)} | "
            f"{str(item['business_days_old'] if item['business_days_old'] is not None else '-').rjust(7)} | "
            f"{item['status']}"
        )
    if report["fx"]:
        lines.extend(
            [
                "",
                "FX Pair  | LastDate   | Source   | CalDays | BusDays | Status",
                "---------+------------+----------+---------+---------+--------",
            ]
        )
        for item in report["fx"]:
            lines.append(
                f"{str(item['pair']).ljust(8)} | "
                f"{str(item['last_date'] or '-').ljust(10)} | "
                f"{str(item['source'] or '-').ljust(8)} | "
                f"{str(item['calendar_days_old'] if item['calendar_days_old'] is not None else '-').rjust(7)} | "
                f"{str(item['business_days_old'] if item['business_days_old'] is not None else '-').rjust(7)} | "
                f"{item['status']}"
            )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Monitor diario de frescura de market.db contra config/decision.yaml."
    )
    parser.add_argument("--market-db", default=None, help="Ruta a market.db.")
    parser.add_argument(
        "--decision",
        default=str(DEFAULT_DECISION_PATH),
        help="Ruta a config/decision.yaml.",
    )
    parser.add_argument(
        "--policy",
        default=str(DEFAULT_POLICY_PATH),
        help="Ruta a config/politica.yaml.",
    )
    parser.add_argument(
        "--rubros",
        default=str(DEFAULT_RUBROS_PATH),
        help="Ruta a config/rubros.yaml.",
    )
    parser.add_argument(
        "--include-research",
        action="store_true",
        help="Incluye también los ETFs de investigación de config/rubros.yaml.",
    )
    parser.add_argument(
        "--journal-db",
        default=None,
        help="Ruta opcional a journal.db para persistir el resultado en data_health_log.",
    )
    parser.add_argument("--as-of", default=None, help="Fecha de referencia YYYY-MM-DD.")
    parser.add_argument(
        "--format",
        choices=["table", "json"],
        default="table",
        help="Formato de salida.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    report = check_data_health(
        market_db=args.market_db,
        decision_path=args.decision,
        policy_path=args.policy,
        rubros_path=args.rubros,
        journal_db=args.journal_db,
        include_research=args.include_research,
        as_of=args.as_of,
    )
    if args.format == "json":
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(render_data_health_table(report))
    return 0 if report["healthy"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
