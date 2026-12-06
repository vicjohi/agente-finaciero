"""Motor determinista de rebalanceo y métricas de cartera con PyPortfolioOpt."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.db.schema import connect_sqlite
from src.engine.validator import (
    ValidationResult,
    load_policy,
    validate_portfolio,
)

_EPSILON = 1e-9


@dataclass(frozen=True)
class RebalanceOrder:
    """Orden sugerida de compra o venta tras cálculo determinista."""

    ticker: str
    bloque: str
    action: str  # "BUY" o "SELL"
    amount_base: float
    estimated_cost_base: float
    cost_pct: float
    current_weight: float
    target_weight: float
    post_weight: float
    within_cost_limit: bool


@dataclass(frozen=True)
class RebalancePlan:
    """Plan completo de rebalanceo y resultado de validación contra politica.yaml."""

    needs_rebalance: bool
    liquidity_reserved_base: float
    investable_contribution_base: float
    orders: list[RebalanceOrder]
    current_weights: dict[str, float]
    target_weights: dict[str, float]
    post_weights: dict[str, float]
    total_estimated_cost_base: float
    validation: ValidationResult


@dataclass(frozen=True)
class PortfolioMetrics:
    """Métricas cuantitativas históricas calculadas con PyPortfolioOpt."""

    expected_annual_return: float
    annual_volatility: float
    sharpe_ratio: float
    min_volatility_weights: dict[str, float]
    tickers: list[str]
    n_observations: int


def _normalize_weights(weights: dict[str, float]) -> dict[str, float]:
    clean = {str(k).upper(): max(0.0, float(v)) for k, v in weights.items() if float(v) > 0}
    total = sum(clean.values())
    if total <= 0:
        return {}
    return {k: v / total for k, v in clean.items()}


def _build_etf_lookup(policy: dict[str, Any]) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    for etf in policy.get("universo_etfs", []):
        lookup[str(etf["ticker"]).upper()] = etf
    return lookup


def load_price_matrix(
    market_db_path: str | Path,
    *,
    tickers: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Lee precios diarios desde market.db en modo :ro y devuelve una matriz fecha x ticker."""
    clauses: list[str] = []
    params: list[Any] = []

    if tickers:
        norm_tickers = [str(t).upper() for t in tickers]
        placeholders = ",".join("?" for _ in norm_tickers)
        clauses.append(f"ticker IN ({placeholders})")
        params.extend(norm_tickers)
    if start_date:
        clauses.append("date >= ?")
        params.append(str(start_date)[:10])
    if end_date:
        clauses.append("date <= ?")
        params.append(str(end_date)[:10])

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = (
        "SELECT date, ticker, COALESCE(adj_close, close) AS px "
        f"FROM prices_daily {where_sql} ORDER BY date ASC, ticker ASC"
    )

    with connect_sqlite(market_db_path, read_only=True) as conn:
        rows = conn.execute(sql, params).fetchall()

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(
        [{"date": r["date"], "ticker": r["ticker"], "px": float(r["px"])} for r in rows]
    )
    df["date"] = pd.to_datetime(df["date"])
    matrix = df.pivot(index="date", columns="ticker", values="px").sort_index()
    matrix = matrix.ffill().dropna(how="any")
    return matrix


def compute_rebalance_plan(
    *,
    positions_base: dict[str, float],
    target_weights: dict[str, float],
    contribution_base: float = 0.0,
    liquidity_base: float | None = None,
    monthly_expense_base: float | None = None,
    fee_pct: float = 0.001,
    allow_sells: bool = True,
    policy: dict[str, Any] | None = None,
    policy_path: str | Path | None = None,
) -> RebalancePlan:
    """Calcula órdenes deterministas para volver a los pesos objetivo respetando politica.yaml."""
    cfg = policy if policy is not None else load_policy(policy_path)
    etf_lookup = _build_etf_lookup(cfg)
    banda = float(cfg["banda_rebalanceo"])
    min_liq_months = float(cfg["liquidez_meses_gasto"])
    max_cost_pct = float(cfg["costo_operacion_max_pct"])

    if contribution_base < 0:
        raise ValueError("contribution_base no puede ser negativo")
    if fee_pct < 0:
        raise ValueError("fee_pct no puede ser negativo")

    pos = {str(k).upper(): max(0.0, float(v)) for k, v in positions_base.items()}
    norm_targets = _normalize_weights(target_weights)
    if not norm_targets:
        raise ValueError("target_weights debe contener al menos un peso positivo")

    all_tickers = sorted(set(pos.keys()) | set(norm_targets.keys()))
    for t in all_tickers:
        pos.setdefault(t, 0.0)
        norm_targets.setdefault(t, 0.0)

    # 1. Prioridad absoluta al colchón mínimo de liquidez (6 meses de gasto).
    liquidity_reserved = 0.0
    investable_contribution = float(contribution_base)
    projected_liquidity_months: float | None = None

    if liquidity_base is not None and monthly_expense_base is not None and monthly_expense_base > 0:
        required_liq = min_liq_months * float(monthly_expense_base)
        deficit_liq = max(0.0, required_liq - float(liquidity_base))
        if deficit_liq > 0 and investable_contribution > 0:
            liquidity_reserved = min(investable_contribution, deficit_liq)
            investable_contribution -= liquidity_reserved
        projected_liquidity_months = (float(liquidity_base) + liquidity_reserved) / float(
            monthly_expense_base
        )

    total_current = sum(pos.values())
    current_weights = {
        t: (pos[t] / total_current if total_current > 0 else 0.0) for t in all_tickers
    }
    breached = any(
        abs(current_weights[t] - norm_targets[t]) > banda + _EPSILON for t in all_tickers
    )

    deltas: dict[str, float] = {t: 0.0 for t in all_tickers}
    if not breached and investable_contribution <= _EPSILON:
        post_positions = dict(pos)
        needs_rebalance = False
    else:
        needs_rebalance = breached or investable_contribution > _EPSILON
        total_post_target = total_current + investable_contribution

        # 2. Priorizar compras con aportes nuevos hacia activos subponderados.
        buy_gaps = {
            t: max(0.0, norm_targets[t] * total_post_target - pos[t]) for t in all_tickers
        }
        total_buy_gap = sum(buy_gaps.values())

        if investable_contribution > _EPSILON and total_buy_gap > _EPSILON:
            for t in all_tickers:
                if buy_gaps[t] > 0:
                    deltas[t] += investable_contribution * (buy_gaps[t] / total_buy_gap)
        elif investable_contribution > _EPSILON:
            for t in all_tickers:
                deltas[t] += investable_contribution * norm_targets[t]

        # 3. Si aún persiste ruptura de banda y se permiten ventas, ajustar posiciones.
        mid_positions = {t: pos[t] + deltas[t] for t in all_tickers}
        mid_total = sum(mid_positions.values())
        mid_weights = {
            t: (mid_positions[t] / mid_total if mid_total > 0 else 0.0) for t in all_tickers
        }
        still_breached = any(
            abs(mid_weights[t] - norm_targets[t]) > banda + _EPSILON for t in all_tickers
        )

        if still_breached and allow_sells and mid_total > _EPSILON:
            for t in all_tickers:
                deltas[t] = (norm_targets[t] * mid_total) - pos[t]

        post_positions = {t: max(0.0, pos[t] + deltas[t]) for t in all_tickers}

    total_post = sum(post_positions.values())
    post_weights = {
        t: (post_positions[t] / total_post if total_post > 0 else 0.0) for t in all_tickers
    }

    within_cost_limit = fee_pct <= max_cost_pct + _EPSILON
    orders: list[RebalanceOrder] = []
    proposed_trades: list[dict[str, Any]] = []
    total_cost = 0.0

    for t in all_tickers:
        diff = deltas[t]
        if abs(diff) < 1e-6:
            continue
        action = "BUY" if diff > 0 else "SELL"
        amount = round(abs(diff), 4)
        est_cost = round(amount * fee_pct, 4)
        total_cost += est_cost
        bloque = str(etf_lookup.get(t, {}).get("bloque", "nucleo"))
        orders.append(
            RebalanceOrder(
                ticker=t,
                bloque=bloque,
                action=action,
                amount_base=amount,
                estimated_cost_base=est_cost,
                cost_pct=round(fee_pct, 6),
                current_weight=round(current_weights[t], 6),
                target_weight=round(norm_targets[t], 6),
                post_weight=round(post_weights[t], 6),
                within_cost_limit=within_cost_limit,
            )
        )
        proposed_trades.append(
            {
                "ticker": t,
                "amount_base": amount,
                "estimated_cost_base": est_cost,
                "cost_pct": fee_pct,
            }
        )

    # Preparar pesos por bloque y TER para el validador determinista.
    block_sums = {"nucleo": 0.0, "satelites": 0.0}
    sat_weights: dict[str, float] = {}
    asset_ters: dict[str, float] = {}
    invested_weights: dict[str, float] = {}

    for t in all_tickers:
        meta = etf_lookup.get(t, {})
        bloque = str(meta.get("bloque", "nucleo"))
        if t in etf_lookup:
            asset_ters[t] = float(meta.get("ter", 0.0))
        if bloque in {"nucleo", "satelites"}:
            block_sums[bloque] += post_weights[t]
            invested_weights[t] = post_weights[t]
        if bloque == "satelites" and post_weights[t] > 0:
            sat_weights[t] = post_weights[t]

    inv_total = sum(block_sums.values())
    norm_blocks = (
        {k: v / inv_total for k, v in block_sums.items()} if inv_total > 0 else None
    )

    validation = validate_portfolio(
        policy=cfg,
        asset_weights=post_weights,
        target_weights=norm_targets,
        block_weights=norm_blocks,
        satellite_weights=sat_weights if sat_weights else None,
        liquidity_months=projected_liquidity_months,
        asset_ters=asset_ters if asset_ters else None,
        proposed_trades=proposed_trades if proposed_trades else None,
    )

    return RebalancePlan(
        needs_rebalance=needs_rebalance,
        liquidity_reserved_base=round(liquidity_reserved, 4),
        investable_contribution_base=round(investable_contribution, 4),
        orders=orders,
        current_weights={k: round(v, 6) for k, v in current_weights.items()},
        target_weights={k: round(v, 6) for k, v in norm_targets.items()},
        post_weights={k: round(v, 6) for k, v in post_weights.items()},
        total_estimated_cost_base=round(total_cost, 4),
        validation=validation,
    )


def compute_portfolio_metrics(
    prices: pd.DataFrame,
    weights: dict[str, float],
    *,
    risk_free_rate: float = 0.04,
) -> PortfolioMetrics:
    """Calcula métricas anualizadas y pesos de mínima varianza con PyPortfolioOpt."""
    if prices.empty or len(prices) < 2:
        raise ValueError("Se requieren al menos 2 observaciones de precios para métricas")

    from pypfopt import EfficientFrontier, expected_returns, risk_models

    norm_w = _normalize_weights(weights)
    cols = [c for c in prices.columns if c in norm_w]
    if not cols:
        cols = list(prices.columns)
        norm_w = {c: 1.0 / len(cols) for c in cols}
    else:
        norm_w = _normalize_weights({c: norm_w[c] for c in cols})

    aligned = prices[cols].dropna(how="any")
    if len(aligned) < 2:
        raise ValueError("Serie de precios alineada insuficiente para PyPortfolioOpt")

    mu = expected_returns.mean_historical_return(aligned, frequency=252)
    cov = risk_models.sample_cov(aligned, frequency=252)

    w_vec = np.array([norm_w.get(c, 0.0) for c in cols], dtype=float)
    exp_ret = float(np.dot(w_vec, mu.to_numpy(dtype=float)))
    vol = float(math.sqrt(max(0.0, float(w_vec @ cov.to_numpy(dtype=float) @ w_vec))))
    sharpe = (exp_ret - risk_free_rate) / vol if vol > _EPSILON else 0.0

    if len(cols) == 1:
        min_vol_weights = {cols[0]: 1.0}
    else:
        try:
            ef = EfficientFrontier(mu, cov)
            ef.min_volatility()
            cleaned = ef.clean_weights()
            min_vol_weights = {str(k): round(float(v), 6) for k, v in cleaned.items()}
        except Exception:
            equal = round(1.0 / len(cols), 6)
            min_vol_weights = {c: equal for c in cols}

    return PortfolioMetrics(
        expected_annual_return=round(exp_ret, 6),
        annual_volatility=round(vol, 6),
        sharpe_ratio=round(sharpe, 6),
        min_volatility_weights=min_vol_weights,
        tickers=list(cols),
        n_observations=int(len(aligned)),
    )


def compute_portfolio_metrics_from_db(
    market_db_path: str | Path,
    weights: dict[str, float],
    *,
    risk_free_rate: float = 0.04,
) -> PortfolioMetrics:
    """Lee precios desde market.db en modo :ro y calcula métricas con PyPortfolioOpt."""
    tickers = [str(t).upper() for t, w in weights.items() if float(w) > 0]
    prices = load_price_matrix(market_db_path, tickers=tickers)
    return compute_portfolio_metrics(prices, weights, risk_free_rate=risk_free_rate)
