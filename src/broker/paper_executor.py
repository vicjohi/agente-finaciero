"""Ejecutor determinista de rebalanceo en Paper Trading con bloqueo estricto."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.broker.ibkr_client import (
    BrokerClient,
    BrokerOrderAck,
    BrokerOrderRequest,
    IBKRGatewayClient,
    assert_paper_trading_mode,
    load_contracts_config,
)
from src.db.journal import (
    has_executed_proposal_hash,
    log_decision,
    log_paper_order,
    log_validator_alerts,
)
from src.engine.decision_gate import (
    BLOQUEADO,
    DecisionResult,
    can_execute,
    canonical_orders_for_hash,
    proposal_hash as compute_proposal_hash,
)
from src.engine.fx import prices_in_base
from src.engine.optimizer import RebalanceOrder, RebalancePlan
from src.engine.validator import (
    PolicyAlert,
    ValidationResult,
    load_policy,
    validate_portfolio,
)


REJECTED_BROKER_STATUSES = frozenset({"Cancelled", "ApiCancelled", "Inactive", "Rejected"})


@dataclass(frozen=True)
class PaperExecutionResult:
    """Resultado consolidado de un intento o ejecución en Paper Trading."""

    approved: bool
    executed: bool
    blocked: bool
    dry_run: bool
    trading_mode: str
    reason: str
    decision_id: int | None
    validation: ValidationResult
    submitted_orders: list[BrokerOrderAck] = field(default_factory=list)
    recorded_order_ids: list[int] = field(default_factory=list)
    decision_status: str = ""
    proposal_hash: str = ""
    simulation_summary: dict[str, Any] | None = None
    residual_cash_base: float = 0.0


def _resolve_fractional_map(
    orders: list[RebalanceOrder],
    contracts: dict[str, dict[str, Any]],
    allow_fractional: bool | None,
) -> dict[str, bool]:
    if allow_fractional is not None:
        return {o.ticker.upper(): bool(allow_fractional) for o in orders}
    return {
        o.ticker.upper(): bool(contracts.get(o.ticker.upper(), {}).get("allow_fractional", False))
        for o in orders
    }


def _compute_order_quantity_and_residual(
    order: RebalanceOrder,
    prices_by_ticker: dict[str, float] | None,
    *,
    allow_fractional: bool = False,
) -> tuple[float, float]:
    if not prices_by_ticker:
        return 0.0, round(float(order.amount_base), 4)
    px = float(prices_by_ticker.get(order.ticker.upper(), 0.0))
    if px <= 0:
        return 0.0, round(float(order.amount_base), 4)
    amt = float(order.amount_base)
    if allow_fractional:
        return round(amt / px, 4), 0.0
    qty = float(math.floor(amt / px))
    residual = round(max(0.0, amt - (qty * px)), 4)
    return qty, residual


def _compute_order_quantity(
    order: RebalanceOrder,
    prices_by_ticker: dict[str, float] | None,
    *,
    allow_fractional: bool = False,
) -> float:
    qty, _ = _compute_order_quantity_and_residual(
        order, prices_by_ticker, allow_fractional=allow_fractional
    )
    return qty


def _revalidate_plan(
    plan: RebalancePlan,
    *,
    policy: dict[str, Any] | None = None,
    policy_path: str | Path | None = None,
) -> ValidationResult:
    """Revalida obligatoriamente cada orden y las alertas del plan contra politica.yaml."""
    cfg = policy if policy is not None else load_policy(policy_path)
    proposed_trades = [
        {
            "ticker": order.ticker,
            "amount_base": order.amount_base,
            "estimated_cost_base": order.estimated_cost_base,
            "cost_pct": order.cost_pct,
        }
        for order in plan.orders
    ]
    recheck = validate_portfolio(
        policy=cfg,
        asset_weights=plan.post_weights,
        target_weights=plan.target_weights,
        proposed_trades=proposed_trades if proposed_trades else None,
    )

    combined_alerts: list[PolicyAlert] = list(plan.validation.alerts)
    seen = {(a.code, a.rule, a.asset, a.message) for a in combined_alerts}
    for alert in recheck.alerts:
        key = (alert.code, alert.rule, alert.asset, alert.message)
        if key not in seen:
            combined_alerts.append(alert)
            seen.add(key)

    has_error = any(a.severity == "ERROR" for a in combined_alerts)
    approved = bool(plan.validation.approved) and bool(recheck.approved) and not has_error
    summary = dict(plan.validation.summary)
    summary["error_count"] = sum(1 for a in combined_alerts if a.severity == "ERROR")
    return ValidationResult(approved=approved, alerts=combined_alerts, summary=summary)


def execute_rebalance_plan(
    plan: RebalancePlan,
    *,
    prices_by_ticker: dict[str, float] | None = None,
    dry_run: bool = True,
    broker_client: BrokerClient | None = None,
    journal_db: str | Path | None = None,
    trading_mode: str | None = None,
    port: int | None = None,
    policy: dict[str, Any] | None = None,
    policy_path: str | Path | None = None,
    rationale: str = "Ciclo de rebalanceo Paper Trading",
    decision_result: DecisionResult | None = None,
    confirmed_hash: str | None = None,
    simulation_summary: dict[str, Any] | None = None,
    require_gate: bool = True,
    fx_snapshot_date: str | None = None,
    fx_pen_usd: float | None = None,
    allow_fractional: bool | None = None,
    contracts_path: str | Path | None = None,
    raw_prices_usd: dict[str, float] | None = None,
) -> PaperExecutionResult:
    """Valida, registra en journal.db y ejecuta (si no es dry_run) órdenes en mode=paper."""
    # 1. Bloqueo inmediato si no es TRADING_MODE=paper o si se intenta puerto live.
    resolved_mode = assert_paper_trading_mode(trading_mode=trading_mode, port=port)

    contracts = load_contracts_config(contracts_path)
    frac_map = _resolve_fractional_map(plan.orders, contracts, allow_fractional)
    canonical_orders = canonical_orders_for_hash(
        plan.orders,
        prices_by_ticker,
        allow_fractional=frac_map,
    )
    plan_hash = (
        compute_proposal_hash(canonical_orders)
        if (canonical_orders and prices_by_ticker)
        else ""
    )
    gate_status = decision_result.status if decision_result is not None else ""
    cfg = policy if policy is not None else load_policy(policy_path)
    base_ccy = str(cfg.get("moneda_base", "USD")).strip().upper()
    usd_map = {str(k).upper(): float(v) for k, v in (raw_prices_usd or {}).items()}

    total_residual_base = 0.0
    qty_and_res_by_ticker: dict[tuple[str, str], tuple[float, float]] = {}
    for order in plan.orders:
        q_val, r_val = _compute_order_quantity_and_residual(
            order,
            prices_by_ticker,
            allow_fractional=frac_map.get(order.ticker.upper(), False),
        )
        qty_and_res_by_ticker[(order.ticker.upper(), order.action.upper())] = (q_val, r_val)
        total_residual_base += r_val
    total_residual_base = round(total_residual_base, 4)

    def _order_usd(order: RebalanceOrder) -> float | None:
        if fx_pen_usd is not None and float(fx_pen_usd) > 0 and base_ccy == "PEN":
            return round(float(order.amount_base) * float(fx_pen_usd), 4)
        if base_ccy == "USD":
            return round(float(order.amount_base), 4)
        return None

    fx_meta: dict[str, Any] = {}
    if fx_snapshot_date is not None:
        fx_meta["fx_snapshot_date"] = str(fx_snapshot_date)[:10]
    if fx_pen_usd is not None:
        fx_meta["fx_pen_usd"] = float(fx_pen_usd)

    # 2. Validación determinista obligatoria contra politica.yaml.
    validation = _revalidate_plan(plan, policy=cfg, policy_path=policy_path)
    recorded_ids: list[int] = []

    if not validation.approved:
        reason = "; ".join(a.message for a in validation.alerts if a.severity == "ERROR") or (
            "Plan rechazado por el validador determinista."
        )
        decision_id = log_decision(
            journal_db,
            action="REBALANCE_PAPER",
            ticker=",".join(o.ticker for o in plan.orders) or "PORTFOLIO",
            rationale=f"Bloqueado por validador: {reason}",
            status="rejected",
            metrics={
                "dry_run": dry_run,
                "mode": resolved_mode,
                "orders_count": len(plan.orders),
                "total_estimated_cost_base": plan.total_estimated_cost_base,
                **fx_meta,
            },
        )
        log_validator_alerts(journal_db, validation.alerts, decision_id=decision_id)

        for order in plan.orders:
            qty, _ = qty_and_res_by_ticker[(order.ticker.upper(), order.action.upper())]
            oid = log_paper_order(
                journal_db,
                mode=resolved_mode,
                dry_run=dry_run,
                ticker=order.ticker,
                bloque=order.bloque,
                action=order.action,
                quantity=qty,
                amount_base=order.amount_base,
                estimated_cost_base=order.estimated_cost_base,
                amount_usd=_order_usd(order),
                fx_pen_usd=fx_pen_usd,
                proposal_hash=plan_hash,
                status="blocked_policy",
                reason=reason,
                decision_id=decision_id,
            )
            recorded_ids.append(oid)

        return PaperExecutionResult(
            approved=False,
            executed=False,
            blocked=True,
            dry_run=dry_run,
            trading_mode=resolved_mode,
            reason=reason,
            decision_id=decision_id,
            validation=validation,
            submitted_orders=[],
            recorded_order_ids=recorded_ids,
            decision_status=gate_status or BLOQUEADO,
            proposal_hash=plan_hash,
            simulation_summary=simulation_summary,
            residual_cash_base=total_residual_base,
        )

    # 3. Sin órdenes necesarias.
    if not plan.orders:
        decision_id = log_decision(
            journal_db,
            action="REBALANCE_PAPER",
            ticker="PORTFOLIO",
            rationale=rationale,
            status="no_action",
            metrics={
                "dry_run": dry_run,
                "mode": resolved_mode,
                "liquidity_reserved_base": plan.liquidity_reserved_base,
            },
        )
        return PaperExecutionResult(
            approved=True,
            executed=False,
            blocked=False,
            dry_run=dry_run,
            trading_mode=resolved_mode,
            reason="Sin órdenes requeridas.",
            decision_id=decision_id,
            validation=validation,
            submitted_orders=[],
            recorded_order_ids=[],
            decision_status=gate_status,
            proposal_hash=plan_hash,
            simulation_summary=simulation_summary,
        )

    # 4. Modo dry-run por defecto: registra órdenes propuestas sin enviarlas al bróker.
    if dry_run:
        if decision_result is not None and decision_result.status == BLOQUEADO and not prices_by_ticker:
            gate_reasons = "; ".join(decision_result.reasons) or "datos insuficientes"
            reason = f"Propuesta bloqueada por decision_gate ({BLOQUEADO}): {gate_reasons}."
            decision_id = log_decision(
                journal_db,
                action="REBALANCE_PAPER",
                ticker=",".join(o.ticker for o in plan.orders),
                rationale=reason,
                status="blocked_gate",
                metrics={
                    "dry_run": True,
                    "mode": resolved_mode,
                    "orders_count": len(plan.orders),
                    "decision_status": BLOQUEADO,
                    "proposal_hash": "",
                    "simulation_summary": simulation_summary or {},
                    **fx_meta,
                },
            )
            return PaperExecutionResult(
                approved=False,
                executed=False,
                blocked=True,
                dry_run=True,
                trading_mode=resolved_mode,
                reason=reason,
                decision_id=decision_id,
                validation=validation,
                submitted_orders=[],
                recorded_order_ids=[],
                decision_status=BLOQUEADO,
                proposal_hash="",
                simulation_summary=simulation_summary,
            )

        decision_id = log_decision(
            journal_db,
            action="REBALANCE_PAPER",
            ticker=",".join(o.ticker for o in plan.orders),
            rationale=f"[dry-run] {rationale}",
            status="dry_run",
            metrics={
                "dry_run": True,
                "mode": resolved_mode,
                "orders_count": len(plan.orders),
                "total_estimated_cost_base": plan.total_estimated_cost_base,
                "residual_cash_base": total_residual_base,
                "decision_status": gate_status,
                "proposal_hash": plan_hash,
                "simulation_summary": simulation_summary or {},
                **fx_meta,
            },
        )
        for order in plan.orders:
            qty, _ = qty_and_res_by_ticker[(order.ticker.upper(), order.action.upper())]
            oid = log_paper_order(
                journal_db,
                mode=resolved_mode,
                dry_run=True,
                ticker=order.ticker,
                bloque=order.bloque,
                action=order.action,
                quantity=qty,
                amount_base=order.amount_base,
                estimated_cost_base=order.estimated_cost_base,
                amount_usd=_order_usd(order),
                fx_pen_usd=fx_pen_usd,
                proposal_hash=plan_hash,
                status="dry_run",
                reason="Simulación local sin envío al bróker (--dry-run).",
                decision_id=decision_id,
            )
            recorded_ids.append(oid)

        return PaperExecutionResult(
            approved=True,
            executed=False,
            blocked=False,
            dry_run=True,
            trading_mode=resolved_mode,
            reason="Plan aprobado y registrado en modo dry-run (sin envío al bróker).",
            decision_id=decision_id,
            validation=validation,
            submitted_orders=[],
            recorded_order_ids=recorded_ids,
            decision_status=gate_status,
            proposal_hash=plan_hash,
            simulation_summary=simulation_summary,
            residual_cash_base=total_residual_base,
        )

    # 4b. Gate determinista obligatorio (calidad, simulación y confirmación ligada al hash).
    if require_gate and (
        decision_result is None or not can_execute(decision_result, canonical_orders, confirmed_hash)
    ):
        gate_reasons = "; ".join(decision_result.reasons) if decision_result else "falta decision_gate"
        reason = (
            f"Ejecución bloqueada por decision_gate ({gate_status or 'SIN_GATE'}): "
            f"{gate_reasons}. Usa --confirm-hash exacto tras validar simulación y frescura."
        )
        decision_id = log_decision(
            journal_db,
            action="REBALANCE_PAPER",
            ticker=",".join(o.ticker for o in plan.orders),
            rationale=reason,
            status="blocked_gate",
            metrics={
                "dry_run": False,
                "mode": resolved_mode,
                "orders_count": len(plan.orders),
                "decision_status": gate_status or BLOQUEADO,
                "proposal_hash": plan_hash,
                "confirmed_hash": confirmed_hash or "",
                "simulation_summary": simulation_summary or {},
                **fx_meta,
            },
        )
        for order in plan.orders:
            qty, _ = qty_and_res_by_ticker[(order.ticker.upper(), order.action.upper())]
            oid = log_paper_order(
                journal_db,
                mode=resolved_mode,
                dry_run=False,
                ticker=order.ticker,
                bloque=order.bloque,
                action=order.action,
                quantity=qty,
                amount_base=order.amount_base,
                estimated_cost_base=order.estimated_cost_base,
                amount_usd=_order_usd(order),
                fx_pen_usd=fx_pen_usd,
                proposal_hash=plan_hash,
                status="blocked_gate",
                reason=reason,
                decision_id=decision_id,
            )
            recorded_ids.append(oid)

        return PaperExecutionResult(
            approved=False,
            executed=False,
            blocked=True,
            dry_run=False,
            trading_mode=resolved_mode,
            reason=reason,
            decision_id=decision_id,
            validation=validation,
            submitted_orders=[],
            recorded_order_ids=recorded_ids,
            decision_status=gate_status or BLOQUEADO,
            proposal_hash=plan_hash,
            simulation_summary=simulation_summary,
            residual_cash_base=total_residual_base,
        )

    # 4c. Protección idempotente contra doble ejecución del mismo proposal_hash.
    if plan_hash and has_executed_proposal_hash(journal_db, plan_hash):
        dup_reason = (
            f"Ejecución bloqueada: el proposal_hash '{plan_hash}' ya fue ejecutado previamente "
            "en journal.db (protección contra órdenes duplicadas)."
        )
        decision_id = log_decision(
            journal_db,
            action="REBALANCE_PAPER",
            ticker=",".join(o.ticker for o in plan.orders),
            rationale=dup_reason,
            status="blocked_duplicate",
            metrics={
                "dry_run": False,
                "mode": resolved_mode,
                "orders_count": len(plan.orders),
                "decision_status": "DUPLICATE",
                "proposal_hash": plan_hash,
                **fx_meta,
            },
        )
        for order in plan.orders:
            qty, _ = qty_and_res_by_ticker[(order.ticker.upper(), order.action.upper())]
            oid = log_paper_order(
                journal_db,
                mode=resolved_mode,
                dry_run=False,
                ticker=order.ticker,
                bloque=order.bloque,
                action=order.action,
                quantity=qty,
                amount_base=order.amount_base,
                estimated_cost_base=order.estimated_cost_base,
                amount_usd=_order_usd(order),
                fx_pen_usd=fx_pen_usd,
                proposal_hash=plan_hash,
                status="blocked_duplicate",
                reason=dup_reason,
                decision_id=decision_id,
            )
            recorded_ids.append(oid)
        return PaperExecutionResult(
            approved=False,
            executed=False,
            blocked=True,
            dry_run=False,
            trading_mode=resolved_mode,
            reason=dup_reason,
            decision_id=decision_id,
            validation=validation,
            submitted_orders=[],
            recorded_order_ids=recorded_ids,
            decision_status="DUPLICATE",
            proposal_hash=plan_hash,
            simulation_summary=simulation_summary,
            residual_cash_base=total_residual_base,
        )

    # 5. Ejecución explícita en Paper Trading (--execute).
    requests: list[tuple[RebalanceOrder, BrokerOrderRequest]] = []
    for order in plan.orders:
        t_up = order.ticker.upper()
        px_base = float((prices_by_ticker or {}).get(t_up, 0.0))
        if px_base <= 0:
            raise ValueError(
                f"No hay precio válido para calcular cantidad en {order.ticker} "
                f"(amount_base={order.amount_base})."
            )
        qty, _ = qty_and_res_by_ticker[(t_up, order.action.upper())]
        if qty <= 0:
            continue
        c_meta = contracts.get(t_up, {})
        primary_exch = str(c_meta.get("primaryExchange") or "").strip()
        exchange = str(c_meta.get("exchange") or "SMART").strip().upper()
        ccy = str(c_meta.get("currency") or "USD").strip().upper()
        buf = float(c_meta.get("limit_buffer_pct", 0.005))
        usd_px = usd_map.get(t_up, 0.0)
        if usd_px <= 0 and base_ccy == "USD":
            usd_px = px_base
        if usd_px > 0:
            if order.action.upper() == "BUY":
                lmt_px = round(usd_px * (1.0 + buf), 4)
            else:
                lmt_px = round(usd_px * max(0.01, 1.0 - buf), 4)
            ord_type = "LMT"
        else:
            lmt_px = None
            ord_type = "MKT"
        requests.append(
            (
                order,
                BrokerOrderRequest(
                    ticker=order.ticker,
                    action=order.action,
                    quantity=qty,
                    amount_base=order.amount_base,
                    currency=ccy,
                    order_type=ord_type,
                    limit_price=lmt_px,
                    exchange=exchange,
                    primary_exchange=primary_exch,
                ),
            )
        )
    if not requests:
        raise ValueError(
            "Ninguna orden alcanzó al menos 1 acción entera con los precios y montos actuales."
        )

    active_client = (
        broker_client
        if broker_client is not None
        else IBKRGatewayClient(port=port, trading_mode=resolved_mode)
    )

    submitted_acks: list[BrokerOrderAck] = []
    active_client.connect()
    try:
        for _, req in requests:
            # Reconfirmación defensiva antes de cada envío.
            assert_paper_trading_mode(trading_mode=resolved_mode, port=port)
            ack = active_client.place_order(req)
            submitted_acks.append(ack)
    finally:
        active_client.disconnect()

    accepted_acks = [a for a in submitted_acks if a.status not in REJECTED_BROKER_STATUSES]
    rejected_acks = [a for a in submitted_acks if a.status in REJECTED_BROKER_STATUSES]
    if accepted_acks and rejected_acks:
        dec_status = "partial_paper"
        exec_ok = True
        app_ok = True
        blocked_flag = False
        rejected_desc = ", ".join(f"{a.ticker}:{a.status}" for a in rejected_acks)
        exec_reason = (
            f"Ejecución parcial en paper: aceptadas={len(accepted_acks)}, "
            f"rechazadas={rejected_desc}."
        )
    elif not accepted_acks:
        dec_status = "rejected_broker"
        exec_ok = False
        app_ok = False
        blocked_flag = True
        rejected_desc = ", ".join(f"{a.ticker}:{a.status}" for a in rejected_acks)
        exec_reason = (
            f"Órdenes rechazadas por el bróker en modo paper ({rejected_desc})."
        )
    else:
        dec_status = "executed_paper"
        exec_ok = True
        app_ok = True
        blocked_flag = False
        exec_reason = "Órdenes enviadas al gateway en modo paper y registradas en journal.db."

    decision_id = log_decision(
        journal_db,
        action="REBALANCE_PAPER",
        ticker=",".join(o.ticker for o in plan.orders),
        rationale=exec_reason if not exec_ok or rejected_acks else rationale,
        status=dec_status,
        metrics={
            "dry_run": False,
            "mode": resolved_mode,
            "orders_count": len(submitted_acks),
            "accepted_count": len(accepted_acks),
            "rejected_count": len(rejected_acks),
            "total_estimated_cost_base": plan.total_estimated_cost_base,
            "residual_cash_base": total_residual_base,
            "decision_status": gate_status,
            "proposal_hash": plan_hash,
            "simulation_summary": simulation_summary or {},
            **fx_meta,
        },
    )

    for (order, req), ack in zip(requests, submitted_acks):
        oid = log_paper_order(
            journal_db,
            mode=resolved_mode,
            dry_run=False,
            ticker=order.ticker,
            bloque=order.bloque,
            action=order.action,
            quantity=req.quantity,
            amount_base=order.amount_base,
            estimated_cost_base=order.estimated_cost_base,
            amount_usd=_order_usd(order),
            fx_pen_usd=fx_pen_usd,
            proposal_hash=plan_hash,
            broker_order_id=ack.broker_order_id,
            status=ack.status,
            reason=ack.message or rationale,
            decision_id=decision_id,
        )
        recorded_ids.append(oid)

    return PaperExecutionResult(
        approved=app_ok,
        executed=exec_ok,
        blocked=blocked_flag,
        dry_run=False,
        trading_mode=resolved_mode,
        reason=exec_reason,
        decision_id=decision_id,
        validation=validation,
        submitted_orders=submitted_acks,
        recorded_order_ids=recorded_ids,
        decision_status=gate_status,
        proposal_hash=plan_hash,
        simulation_summary=simulation_summary,
        residual_cash_base=total_residual_base,
    )
