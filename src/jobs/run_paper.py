"""CLI para ejecutar un ciclo de rebalanceo en Paper Trading con --dry-run por defecto."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from dotenv import load_dotenv

from src.broker.ibkr_client import (
    BrokerClient,
    IBKRGatewayClient,
    LiveTradingBlockedError,
    assert_paper_trading_mode,
)
from src.broker.paper_executor import PaperExecutionResult, execute_rebalance_plan
from src.db.schema import (
    connect_sqlite,
    resolve_market_db_path,
    resolve_personal_db_path,
)
from src.engine.optimizer import compute_rebalance_plan
from src.engine.validator import load_policy

DEFAULT_POLICY_PATH = Path("config/politica.yaml")


def _parse_targets(raw: str | None) -> dict[str, float] | None:
    if not raw or not raw.strip():
        return None
    targets: dict[str, float] = {}
    for item in raw.split(","):
        pair = item.strip()
        if not pair:
            continue
        if "=" not in pair:
            raise ValueError(f"Formato inválido en --targets: '{pair}' (usa TICKER=PESO).")
        ticker, val = pair.split("=", 1)
        targets[ticker.strip().upper()] = float(val.strip())
    return targets


def _load_latest_market_prices(
    market_db_path: Path,
    tickers: list[str],
) -> dict[str, float]:
    if not market_db_path.is_file() or not tickers:
        return {}
    placeholders = ",".join("?" for _ in tickers)
    sql = f"""
    SELECT p.ticker, COALESCE(p.adj_close, p.close) AS px
    FROM prices_daily p
    JOIN (
        SELECT ticker, MAX(date) AS max_date
        FROM prices_daily
        WHERE ticker IN ({placeholders})
        GROUP BY ticker
    ) latest
      ON latest.ticker = p.ticker AND latest.max_date = p.date
    """
    with connect_sqlite(market_db_path, read_only=True) as conn:
        rows = conn.execute(sql, tickers).fetchall()
    return {str(r["ticker"]).upper(): float(r["px"]) for r in rows}


def run_paper_cycle(
    *,
    personal_db: str | Path | None = None,
    market_db: str | Path | None = None,
    journal_db: str | Path | None = None,
    policy_path: str | Path | None = None,
    contribution_base: float = 0.0,
    target_weights: dict[str, float] | None = None,
    fee_pct: float = 0.001,
    allow_sells: bool = True,
    dry_run: bool = True,
    broker_client: BrokerClient | None = None,
    trading_mode: str | None = None,
    ibkr_host: str | None = None,
    ibkr_port: int | None = None,
    client_id: int = 1,
) -> PaperExecutionResult:
    """Lee personal.db y market.db en :ro, calcula rebalanceo y ejecuta en mode=paper."""
    load_dotenv()

    resolved_mode = assert_paper_trading_mode(trading_mode=trading_mode, port=ibkr_port)
    policy = load_policy(policy_path or DEFAULT_POLICY_PATH)
    resolved_personal = resolve_personal_db_path(personal_db)
    resolved_market = resolve_market_db_path(market_db)

    if not resolved_personal.is_file():
        raise FileNotFoundError(
            f"No existe personal.db en '{resolved_personal}'. Ejecuta primero el perfil ingest."
        )

    with connect_sqlite(resolved_personal, read_only=True) as conn:
        pos_rows = conn.execute(
            """
            SELECT ticker, bloque, market_price, valor_mercado_base, peso_portafolio_invertido
            FROM v_posiciones
            """
        ).fetchall()
        liq_row = conn.execute(
            "SELECT liquidez_total_base, gasto_mensual_promedio_base FROM v_liquidez_meses"
        ).fetchone()

    positions_base: dict[str, float] = {}
    fallback_prices: dict[str, float] = {}
    default_targets: dict[str, float] = {}

    for row in pos_rows:
        ticker = str(row["ticker"]).upper()
        bloque = str(row["bloque"])
        px = float(row["market_price"] or 0.0)
        if px > 0:
            fallback_prices[ticker] = px
        if bloque in {"nucleo", "satelites"}:
            positions_base[ticker] = positions_base.get(ticker, 0.0) + float(
                row["valor_mercado_base"] or 0.0
            )
            w = float(row["peso_portafolio_invertido"] or 0.0)
            if w > 0:
                default_targets[ticker] = default_targets.get(ticker, 0.0) + w

    resolved_targets = target_weights or default_targets or {"VWRA": 0.80, "AGGU": 0.20}
    all_tickers = sorted(set(positions_base.keys()) | set(resolved_targets.keys()))

    market_prices = _load_latest_market_prices(resolved_market, all_tickers)
    prices_by_ticker = {**fallback_prices, **market_prices}

    liq_base = float(liq_row["liquidez_total_base"]) if liq_row is not None else None
    monthly_expense = (
        float(liq_row["gasto_mensual_promedio_base"]) if liq_row is not None else None
    )

    plan = compute_rebalance_plan(
        positions_base=positions_base,
        target_weights=resolved_targets,
        contribution_base=contribution_base,
        liquidity_base=liq_base,
        monthly_expense_base=monthly_expense,
        fee_pct=fee_pct,
        allow_sells=allow_sells,
        policy=policy,
    )

    active_client = broker_client
    if active_client is None and not dry_run:
        active_client = IBKRGatewayClient(
            host=ibkr_host,
            port=ibkr_port,
            client_id=client_id,
            trading_mode=resolved_mode,
        )

    return execute_rebalance_plan(
        plan,
        prices_by_ticker=prices_by_ticker,
        dry_run=dry_run,
        broker_client=active_client,
        journal_db=journal_db,
        trading_mode=resolved_mode,
        port=ibkr_port,
        policy=policy,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ejecuta un ciclo de rebalanceo en Paper Trading (--dry-run por defecto)."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="Modo seguro por defecto: registra órdenes propuestas sin enviarlas.",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Envía órdenes al ib-gateway (solo si TRADING_MODE=paper y validador aprueba).",
    )
    parser.add_argument("--contribution", type=float, default=0.0)
    parser.add_argument(
        "--targets",
        default=None,
        help="Pesos objetivo separados por coma, ej. VWRA=0.66,AGGU=0.20,IUIT=0.045,DTLA=0.045,IGLN=0.05",
    )
    parser.add_argument("--fee-pct", type=float, default=0.001)
    parser.add_argument("--no-sells", action="store_true")
    parser.add_argument("--personal-db", default=None)
    parser.add_argument("--market-db", default=None)
    parser.add_argument("--journal-db", default=None)
    parser.add_argument("--policy", default=str(DEFAULT_POLICY_PATH))
    parser.add_argument("--ibkr-host", default=None)
    parser.add_argument("--ibkr-port", type=int, default=None)
    parser.add_argument("--client-id", type=int, default=1)
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    broker_client: BrokerClient | None = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    dry_run = not bool(args.execute)

    try:
        result = run_paper_cycle(
            personal_db=args.personal_db,
            market_db=args.market_db,
            journal_db=args.journal_db,
            policy_path=args.policy,
            contribution_base=args.contribution,
            target_weights=_parse_targets(args.targets),
            fee_pct=args.fee_pct,
            allow_sells=not bool(args.no_sells),
            dry_run=dry_run,
            broker_client=broker_client,
            ibkr_host=args.ibkr_host,
            ibkr_port=args.ibkr_port,
            client_id=args.client_id,
        )
    except LiveTradingBlockedError as exc:
        print(f"[run-paper] BLOQUEADO | {exc}")
        return 1

    print(
        "[run-paper] "
        f"mode={result.trading_mode} dry_run={result.dry_run} "
        f"approved={result.approved} executed={result.executed} "
        f"blocked={result.blocked} orders={len(result.recorded_order_ids)}"
    )
    print(f"[run-paper] {result.reason}")
    return 2 if result.blocked else 0


if __name__ == "__main__":
    raise SystemExit(main())
