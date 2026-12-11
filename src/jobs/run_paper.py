"""CLI para ejecutar un ciclo de rebalanceo en Paper Trading con --dry-run por defecto."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from typing import Any, Sequence

from dotenv import load_dotenv

from src.broker.ibkr_client import (
    BrokerClient,
    IBKRGatewayClient,
    LiveTradingBlockedError,
    assert_paper_trading_mode,
    load_contracts_config,
)
from src.broker.paper_executor import (
    PaperExecutionResult,
    execute_rebalance_plan,
)
from src.db.schema import (
    connect_sqlite,
    resolve_market_db_path,
    resolve_personal_db_path,
)
from src.engine.decision_gate import (
    DEFAULT_DECISION_CONFIG_PATH,
    DecisionInput,
    evaluate as evaluate_decision_gate,
    load_decision_thresholds,
    validate_market_data_quality,
)
from src.engine.fx import (
    FxStaleError,
    FxUnavailableError,
    get_usd_per_pen,
    prices_in_base,
    today_lima,
)
from src.engine.optimizer import compute_rebalance_plan, resolve_cost_config
from src.engine.simulator import simulate_from_market_db
from src.engine.validator import (
    compute_effective_liquidity_base,
    load_policy,
    load_target_portfolio,
)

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
    *,
    as_of: date | None = None,
) -> tuple[dict[str, float], dict[str, str]]:
    if not market_db_path.is_file() or not tickers:
        return {}, {}
    placeholders = ",".join("?" for _ in tickers)
    params: list[Any] = list(tickers)
    date_filter = ""
    if as_of is not None:
        date_filter = "AND date <= ?"
        params.append(as_of.isoformat())
    sql = f"""
    SELECT p.ticker, COALESCE(p.adj_close, p.close) AS px, p.currency
    FROM prices_daily p
    JOIN (
        SELECT ticker, MAX(date) AS max_date
        FROM prices_daily
        WHERE ticker IN ({placeholders}) {date_filter}
        GROUP BY ticker
    ) latest
      ON latest.ticker = p.ticker AND latest.max_date = p.date
    """
    with connect_sqlite(market_db_path, read_only=True) as conn:
        rows = conn.execute(sql, params).fetchall()
    prices = {str(r["ticker"]).upper(): float(r["px"]) for r in rows if r["px"] is not None}
    currencies = {
        str(r["ticker"]).upper(): str(r["currency"] or "USD").strip().upper()
        for r in rows
    }
    return prices, currencies


def _load_latest_fx_pen_usd(
    market_db_path: Path,
    *,
    as_of: date | None = None,
) -> tuple[float | None, str | None]:
    if not market_db_path.is_file():
        return None, None
    params: list[Any] = []
    date_filter = ""
    if as_of is not None:
        date_filter = "AND date <= ?"
        params.append(as_of.isoformat())
    with connect_sqlite(market_db_path, read_only=True) as conn:
        row = conn.execute(
            f"""
            SELECT rate, date
            FROM fx_rates
            WHERE upper(base_currency) = 'PEN' AND upper(quote_currency) = 'USD' {date_filter}
            ORDER BY date DESC
            LIMIT 1
            """,
            params,
        ).fetchone()
    if row is None or float(row["rate"]) <= 0:
        return None, None
    return float(row["rate"]), str(row["date"])[:10]


def run_paper_cycle(
    *,
    personal_db: str | Path | None = None,
    market_db: str | Path | None = None,
    journal_db: str | Path | None = None,
    policy_path: str | Path | None = None,
    objetivo_path: str | Path | None = None,
    contribution_base: float = 0.0,
    target_weights: dict[str, float] | None = None,
    fee_pct: float | None = None,
    allow_sells: bool = True,
    dry_run: bool = True,
    broker_client: BrokerClient | None = None,
    trading_mode: str | None = None,
    ibkr_host: str | None = None,
    ibkr_port: int | None = None,
    client_id: int = 1,
    as_of: date | None = None,
    confirmed_hash: str | None = None,
    decision_config_path: str | Path | None = None,
    allow_fractional: bool | None = None,
    contracts_path: str | Path | None = None,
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
            """
            SELECT liquidez_efectivo_base, liquidez_etf_base, liquidez_total_base,
                   gasto_mensual_promedio_base, meses_liquidez
            FROM v_liquidez_meses
            """
        ).fetchone()
        max_pos_date = conn.execute("SELECT MAX(as_of_date) FROM positions").fetchone()[0]
        max_cash_date = conn.execute("SELECT MAX(as_of_date) FROM cash_balances").fetchone()[0]
        max_tx_date = conn.execute("SELECT MAX(date) FROM transactions").fetchone()[0]
        fx_ref_rows = conn.execute(
            "SELECT currency, as_of_date FROM fx_reference WHERE as_of_date != '1970-01-01'"
        ).fetchall()

    positions_base: dict[str, float] = {}
    fallback_prices: dict[str, float] = {}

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

    resolved_targets = target_weights or load_target_portfolio(objetivo_path, policy=policy)
    all_tickers = sorted(set(positions_base.keys()) | set(resolved_targets.keys()))
    effective_as_of = as_of or today_lima()
    base_ccy = str(policy.get("moneda_base", "USD")).upper()

    try:
        thresholds = load_decision_thresholds(
            decision_config_path or DEFAULT_DECISION_CONFIG_PATH
        )
    except FileNotFoundError:
        thresholds = {
            "max_antiguedad_dias": {"precios": 5, "fx": 5, "personal": 35},
            "calidad_datos": {"max_salto_diario_pct": 0.35, "min_observaciones_metrica": 2},
        }
    fx_max_age = int((thresholds.get("max_antiguedad_dias") or {}).get("fx", 5))

    market_prices, ticker_currencies = _load_latest_market_prices(
        resolved_market, all_tickers, as_of=effective_as_of
    )
    raw_prices = {**fallback_prices, **market_prices}
    fx_pen_usd: float | None = None
    fx_snapshot_date: str | None = None
    fx_stale_errors: tuple[str, ...] = ()
    prices_by_ticker: dict[str, float] | None

    if base_ccy == "PEN":
        try:
            fx_pen_usd, fx_obs_date = get_usd_per_pen(
                resolved_market, effective_as_of, max_age_days=fx_max_age
            )
            fx_snapshot_date = fx_obs_date.isoformat()
            prices_by_ticker = prices_in_base(
                raw_prices,
                fx_pen_usd,
                base_currency=base_ccy,
                ticker_currencies=ticker_currencies,
            )
        except FxStaleError as exc:
            fx_pen_usd = None
            fx_snapshot_date = None
            prices_by_ticker = None
            fx_stale_errors = (str(exc),)
    else:
        fx_pen_usd, fx_snapshot_date = _load_latest_fx_pen_usd(
            resolved_market, as_of=effective_as_of
        )
        prices_by_ticker = raw_prices

    if liq_row is not None:
        liq_base = compute_effective_liquidity_base(
            float(liq_row["liquidez_efectivo_base"] or 0.0),
            float(liq_row["liquidez_etf_base"] or 0.0),
            policy,
        )
        monthly_expense = float(liq_row["gasto_mensual_promedio_base"])
        current_liq_months = (
            (liq_base / monthly_expense)
            if monthly_expense > 0
            else float(liq_row["meses_liquidez"])
        )
    else:
        liq_base = None
        monthly_expense = None
        current_liq_months = None

    plan = compute_rebalance_plan(
        positions_base=positions_base,
        target_weights=resolved_targets,
        contribution_base=contribution_base,
        liquidity_base=liq_base,
        monthly_expense_base=monthly_expense,
        fee_pct=fee_pct,
        fx_pen_usd=fx_pen_usd,
        allow_sells=allow_sells,
        policy=policy,
    )

    ref_ccys = {str(r["currency"]).upper() for r in fx_ref_rows}
    quality_info = validate_market_data_quality(
        resolved_market,
        all_tickers,
        base_currency=base_ccy,
        fx_currencies=ref_ccys,
        thresholds=thresholds,
        as_of=effective_as_of,
    )

    fx_dt = quality_info["fx_date"]
    if fx_dt is None:
        fx_ref_dates = [str(r["as_of_date"])[:10] for r in fx_ref_rows if r["as_of_date"]]
        if fx_ref_dates:
            fx_dt = date.fromisoformat(max(fx_ref_dates))
    personal_dates = [
        str(d)[:10] for d in (max_pos_date, max_cash_date, max_tx_date) if d and str(d).strip()
    ]
    personal_dt = date.fromisoformat(max(personal_dates)) if personal_dates else None

    projected_liq_months: float | None = None
    if liq_base is not None and monthly_expense is not None and monthly_expense > 0:
        projected_liq_months = (liq_base + plan.liquidity_reserved_base) / monthly_expense

    drifts = [
        abs(plan.current_weights.get(t, 0.0) - plan.target_weights.get(t, 0.0))
        for t in set(plan.current_weights) | set(plan.target_weights)
    ]
    max_drift = max(drifts) if drifts else 0.0
    est_cost_pct = max((o.cost_pct for o in plan.orders), default=0.0)

    all_quality_errors = tuple(dict.fromkeys([*quality_info["errors"], *fx_stale_errors]))
    simulation_done = False
    sim_summary: dict[str, Any] | None = None
    if plan.orders and resolved_market.is_file() and not all_quality_errors:
        try:
            cost_cfg = resolve_cost_config(policy)
            sim_res = simulate_from_market_db(
                resolved_market,
                target_weights=resolved_targets,
                fees=float(fee_pct) if fee_pct is not None else cost_cfg["fee_pct"],
                slippage=cost_cfg["slippage_pct"],
                policy_path=policy_path or DEFAULT_POLICY_PATH,
                rebalance_freq="M",
                denominate="PEN" if base_ccy == "PEN" else "USD",
                fx_spread_pct=cost_cfg["fx_spread_compra_pct"] if base_ccy == "PEN" else 0.0,
            )
            simulation_done = True
            sim_summary = {
                "start_date": sim_res.start_date,
                "end_date": sim_res.end_date,
                "total_return": sim_res.total_return,
                "cagr": sim_res.cagr,
                "max_drawdown": sim_res.max_drawdown,
                "sharpe_ratio": sim_res.sharpe_ratio,
                "benchmark_return": sim_res.benchmark_return,
            }
        except Exception:
            simulation_done = False
    elif not plan.orders:
        simulation_done = True

    gate_result = evaluate_decision_gate(
        DecisionInput(
            as_of=effective_as_of,
            price_dates=quality_info["price_dates"],
            required_tickers=tuple(all_tickers),
            fx_date=fx_dt,
            personal_date=personal_dt,
            liquidity_months=current_liq_months,
            max_drift=max_drift,
            contribution=float(contribution_base),
            estimated_cost_pct=est_cost_pct,
            validator_approved=bool(plan.validation.approved),
            simulation_done=simulation_done,
            projected_liquidity_months=projected_liq_months,
            data_quality_errors=all_quality_errors,
        ),
        policy,
        thresholds,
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
        decision_result=gate_result,
        confirmed_hash=confirmed_hash,
        simulation_summary=sim_summary,
        require_gate=True,
        fx_snapshot_date=fx_snapshot_date,
        fx_pen_usd=fx_pen_usd,
        allow_fractional=allow_fractional,
        contracts_path=contracts_path,
        raw_prices_usd={
            t: px
            for t, px in raw_prices.items()
            if ticker_currencies.get(t, "USD") == "USD"
        },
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
    parser.add_argument("--fee-pct", type=float, default=None)
    parser.add_argument("--no-sells", action="store_true")
    parser.add_argument("--personal-db", default=None)
    parser.add_argument("--market-db", default=None)
    parser.add_argument("--journal-db", default=None)
    parser.add_argument("--policy", default=str(DEFAULT_POLICY_PATH))
    parser.add_argument("--objetivo", default=None, help="Ruta a config/objetivo.yaml.")
    parser.add_argument("--ibkr-host", default=None)
    parser.add_argument("--ibkr-port", type=int, default=None)
    parser.add_argument("--client-id", type=int, default=1)
    parser.add_argument("--as-of", default=None, help="Fecha de corte YYYY-MM-DD.")
    parser.add_argument(
        "--confirm-hash",
        default=None,
        help="Hash SHA-256 de confirmación obtenido en --dry-run (obligatorio con --execute).",
    )
    parser.add_argument(
        "--decision-config",
        default=str(DEFAULT_DECISION_CONFIG_PATH),
        help="Ruta a config/decision.yaml.",
    )
    parser.add_argument(
        "--contracts",
        default=None,
        help="Ruta a config/contratos.yaml.",
    )
    parser.add_argument(
        "--check-contracts",
        action="store_true",
        help="Solo califica contratos contra ib-gateway en paper sin enviar órdenes.",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    broker_client: BrokerClient | None = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.check_contracts:
        contracts = load_contracts_config(args.contracts)
        client = (
            broker_client
            if broker_client is not None
            else IBKRGatewayClient(host=args.ibkr_host, port=args.ibkr_port, client_id=args.client_id)
        )
        client.connect()
        try:
            checks = client.verify_contracts(contracts)  # type: ignore[attr-defined]
        finally:
            client.disconnect()
        all_ok = all(bool(item.get("ok")) for item in checks)
        for item in checks:
            tag = "OK" if item.get("ok") else "FAIL"
            print(
                f"[check-contracts] {tag} | {item['ticker']} "
                f"exch={item['exchange']}/{item['primaryExchange']} "
                f"conId={item['conId']} err={item['error']}"
            )
        return 0 if all_ok else 2

    dry_run = not bool(args.execute)
    parsed_as_of = date.fromisoformat(args.as_of[:10]) if args.as_of else None

    try:
        result = run_paper_cycle(
            personal_db=args.personal_db,
            market_db=args.market_db,
            journal_db=args.journal_db,
            policy_path=args.policy,
            objetivo_path=args.objetivo,
            contribution_base=args.contribution,
            target_weights=_parse_targets(args.targets),
            fee_pct=args.fee_pct,
            allow_sells=not bool(args.no_sells),
            dry_run=dry_run,
            broker_client=broker_client,
            ibkr_host=args.ibkr_host,
            ibkr_port=args.ibkr_port,
            client_id=args.client_id,
            as_of=parsed_as_of,
            confirmed_hash=args.confirm_hash,
            decision_config_path=args.decision_config,
            contracts_path=args.contracts,
        )
    except (LiveTradingBlockedError, FxUnavailableError, FxStaleError) as exc:
        print(f"[run-paper] BLOQUEADO | {exc}")
        return 1

    print(
        "[run-paper] "
        f"mode={result.trading_mode} dry_run={result.dry_run} "
        f"decision_status={result.decision_status} "
        f"approved={result.approved} executed={result.executed} "
        f"blocked={result.blocked} orders={len(result.recorded_order_ids)} "
        f"proposal_hash={result.proposal_hash}"
    )
    print(f"[run-paper] {result.reason}")
    return 2 if result.blocked else 0


if __name__ == "__main__":
    raise SystemExit(main())
