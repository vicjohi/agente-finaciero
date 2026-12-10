"""Refresco determinista de fx_reference y valoración mark-to-market en personal.db."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from typing import Any, Sequence

from dotenv import load_dotenv

from src.db.schema import (
    connect_sqlite,
    init_personal_db,
    resolve_market_db_path,
    resolve_personal_db_path,
)
from src.engine.fx import FxUnavailableError, get_usd_per_pen
from src.engine.validator import DEFAULT_POLICY_PATH, load_policy
from src.jobs.ingest_personal import upsert_fx_reference


def _latest_fx_pair(
    conn: Any,
    base_currency: str,
    quote_currency: str,
    *,
    as_of: str | None = None,
) -> tuple[float, str] | None:
    params: list[Any] = [base_currency.upper(), quote_currency.upper()]
    date_filter = ""
    if as_of:
        date_filter = "AND date <= ?"
        params.append(str(as_of)[:10])

    row = conn.execute(
        f"""
        SELECT rate, date
        FROM fx_rates
        WHERE upper(base_currency) = ? AND upper(quote_currency) = ? {date_filter}
        ORDER BY date DESC
        LIMIT 1
        """,
        params,
    ).fetchone()
    if row is None:
        return None
    rate = float(row["rate"])
    if rate <= 0:
        return None
    return rate, str(row["date"])[:10]


def refresh_fx_reference(
    personal_db: str | Path | None,
    market_db: str | Path | None,
    *,
    policy: dict[str, Any] | None = None,
    policy_path: str | Path | None = None,
    as_of: str | None = None,
    max_age_days: int | None = None,
) -> dict[str, Any]:
    """Lee fx_rates de market.db (:ro) y actualiza fx_reference en personal.db."""
    load_dotenv()
    cfg = policy if policy is not None else load_policy(policy_path or DEFAULT_POLICY_PATH)
    base_ccy = str(cfg.get("moneda_base", "PEN")).strip().upper() or "PEN"

    resolved_personal = init_personal_db(personal_db, moneda_base=base_ccy)
    resolved_market = resolve_market_db_path(market_db)
    if not resolved_market.is_file():
        raise FileNotFoundError(f"No existe market.db en '{resolved_market}'.")

    cutoff_ref = as_of or date.today().isoformat()
    pen_usd: tuple[float, str] | None = None
    if base_ccy == "PEN":
        try:
            pen_rate, pen_obs_dt = get_usd_per_pen(
                resolved_market, cutoff_ref, max_age_days=max_age_days
            )
            pen_usd = (pen_rate, pen_obs_dt.isoformat())
        except FxUnavailableError as exc:
            raise ValueError(str(exc)) from exc
        with connect_sqlite(resolved_market, read_only=True) as m_conn:
            eur_usd = _latest_fx_pair(m_conn, "EUR", "USD", as_of=as_of)
    else:
        with connect_sqlite(resolved_market, read_only=True) as m_conn:
            pen_usd = _latest_fx_pair(m_conn, "PEN", "USD", as_of=as_of)
            eur_usd = _latest_fx_pair(m_conn, "EUR", "USD", as_of=as_of)

    rates_to_upsert: list[dict[str, Any]] = []
    if base_ccy == "PEN":
        assert pen_usd is not None
        pen_per_usd_rate, pen_dt = pen_usd
        usd_to_pen = 1.0 / pen_per_usd_rate
        rates_to_upsert.append(
            {
                "currency": "USD",
                "rate_to_base": round(usd_to_pen, 8),
                "as_of_date": pen_dt,
            }
        )
        if eur_usd is not None:
            eur_usd_rate, eur_dt = eur_usd
            rates_to_upsert.append(
                {
                    "currency": "EUR",
                    "rate_to_base": round(eur_usd_rate / pen_per_usd_rate, 8),
                    "as_of_date": min(pen_dt, eur_dt),
                }
            )
    elif base_ccy == "USD":
        if pen_usd is not None:
            rates_to_upsert.append(
                {
                    "currency": "PEN",
                    "rate_to_base": round(pen_usd[0], 8),
                    "as_of_date": pen_usd[1],
                }
            )
        if eur_usd is not None:
            rates_to_upsert.append(
                {
                    "currency": "EUR",
                    "rate_to_base": round(eur_usd[0], 8),
                    "as_of_date": eur_usd[1],
                }
            )
    else:
        raise ValueError(f"moneda_base no soportada en refresh_fx_reference: '{base_ccy}'")

    updated = upsert_fx_reference(resolved_personal, rates_to_upsert, moneda_base=base_ccy)
    return {
        "moneda_base": base_ccy,
        "updated": updated,
        "rates": rates_to_upsert,
    }


def mark_positions_to_market(
    personal_db: str | Path | None,
    market_db: str | Path | None,
    *,
    as_of: str | None = None,
) -> dict[str, Any]:
    """Actualiza positions.market_price y as_of_date con el último cierre en market.db (:ro)."""
    resolved_personal = resolve_personal_db_path(personal_db)
    resolved_market = resolve_market_db_path(market_db)
    if not resolved_personal.is_file():
        raise FileNotFoundError(f"No existe personal.db en '{resolved_personal}'.")
    if not resolved_market.is_file():
        raise FileNotFoundError(f"No existe market.db en '{resolved_market}'.")

    with connect_sqlite(resolved_personal, read_only=True) as p_conn:
        pos_tickers = [
            str(r["ticker"]).strip().upper()
            for r in p_conn.execute(
                "SELECT DISTINCT ticker FROM positions WHERE quantity > 0"
            ).fetchall()
            if str(r["ticker"] or "").strip()
        ]

    if not pos_tickers:
        return {"updated_tickers": [], "stale_tickers": []}

    latest_prices: dict[str, tuple[float, str]] = {}
    with connect_sqlite(resolved_market, read_only=True) as m_conn:
        for ticker in pos_tickers:
            params: list[Any] = [ticker]
            date_filter = ""
            if as_of:
                date_filter = "AND date <= ?"
                params.append(str(as_of)[:10])
            row = m_conn.execute(
                f"""
                SELECT COALESCE(adj_close, close) AS px, date
                FROM prices_daily
                WHERE ticker = ? {date_filter}
                ORDER BY date DESC
                LIMIT 1
                """,
                params,
            ).fetchone()
            if row is not None and row["px"] is not None and float(row["px"]) > 0:
                latest_prices[ticker] = (float(row["px"]), str(row["date"])[:10])

    updated_tickers: list[str] = []
    stale_tickers: list[str] = []
    with connect_sqlite(resolved_personal, read_only=False) as p_conn:
        for ticker in sorted(pos_tickers):
            if ticker in latest_prices:
                px, dt = latest_prices[ticker]
                p_conn.execute(
                    """
                    UPDATE positions
                    SET market_price = ?, as_of_date = ?
                    WHERE upper(ticker) = ?
                    """,
                    (round(px, 6), dt, ticker),
                )
                updated_tickers.append(ticker)
            else:
                stale_tickers.append(ticker)

    return {
        "updated_tickers": updated_tickers,
        "stale_tickers": stale_tickers,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Refresca fx_reference y valora posiciones a mercado desde market.db (:ro)."
    )
    parser.add_argument("--personal-db", default=None)
    parser.add_argument("--market-db", default=None)
    parser.add_argument("--policy", default=str(DEFAULT_POLICY_PATH))
    parser.add_argument("--as-of", default=None, help="Fecha de corte YYYY-MM-DD.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    fx_res = refresh_fx_reference(
        args.personal_db,
        args.market_db,
        policy_path=args.policy,
        as_of=args.as_of,
    )
    mtm_res = mark_positions_to_market(
        args.personal_db,
        args.market_db,
        as_of=args.as_of,
    )
    print(
        f"[refresh-fx] base={fx_res['moneda_base']} fx_updated={fx_res['updated']} "
        f"mtm_updated={len(mtm_res['updated_tickers'])} stale={mtm_res['stale_tickers']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
