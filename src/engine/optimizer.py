"""Motor determinista de rebalanceo y métricas de cartera con PyPortfolioOpt."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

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


def resolve_cost_config(policy: dict[str, Any] | None) -> dict[str, float]:
    """Resuelve los parámetros unificados de costos desde config/politica.yaml."""
    cfg = policy or {}
    costos = cfg.get("costos") or {}
    fx_cfg = cfg.get("fx") or {}
    include_fx = bool(cfg.get("costo_operacion_incluye_fx", False))
    return {
        "fee_pct": float(costos.get("fee_pct", 0.001)),
        "slippage_pct": float(costos.get("slippage_pct", 0.0)),
        "min_fee_usd": float(costos.get("min_fee_usd", 0.0)),
        "fx_spread_compra_pct": float(fx_cfg.get("spread_compra_pct", 0.0)) if include_fx else 0.0,
        "fx_spread_venta_pct": float(fx_cfg.get("spread_venta_pct", 0.0)) if include_fx else 0.0,
    }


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


def _order_cost_pct_for_amount(
    amount: float,
    *,
    resolved_fee_pct: float,
    min_fee_base: float,
    resolved_slippage_pct: float,
    fx_spread: float,
) -> float:
    if amount <= 0:
        return 0.0
    broker_fee_base = max(amount * resolved_fee_pct, min_fee_base)
    return (broker_fee_base / amount) + resolved_slippage_pct + fx_spread


def compute_rebalance_plan(
    *,
    positions_base: dict[str, float],
    target_weights: dict[str, float],
    contribution_base: float = 0.0,
    liquidity_base: float | None = None,
    monthly_expense_base: float | None = None,
    fee_pct: float | None = None,
    fx_spread_pct: float = 0.0,
    slippage_pct: float | None = None,
    min_fee_usd: float | None = None,
    fx_pen_usd: float | None = None,
    allow_sells: bool = True,
    concentrate_orders: bool = True,
    policy: dict[str, Any] | None = None,
    policy_path: str | Path | None = None,
) -> RebalancePlan:
    """Calcula órdenes deterministas para volver a los pesos objetivo respetando politica.yaml."""
    cfg = policy if policy is not None else load_policy(policy_path)
    etf_lookup = _build_etf_lookup(cfg)
    cost_cfg = resolve_cost_config(cfg)
    resolved_fee_pct = float(fee_pct) if fee_pct is not None else cost_cfg["fee_pct"]
    resolved_slippage_pct = (
        float(slippage_pct) if slippage_pct is not None else cost_cfg["slippage_pct"]
    )
    resolved_min_fee_usd = (
        float(min_fee_usd) if min_fee_usd is not None else cost_cfg["min_fee_usd"]
    )
    base_ccy = str(cfg.get("moneda_base", "USD")).strip().upper()
    banda = float(cfg["banda_rebalanceo"])
    min_liq_months = float(cfg["liquidez_meses_gasto"])
    max_cost_pct = float(cfg["costo_operacion_max_pct"])

    if contribution_base < 0:
        raise ValueError("contribution_base no puede ser negativo")
    if resolved_fee_pct < 0:
        raise ValueError("fee_pct no puede ser negativo")
    if fx_spread_pct < 0:
        raise ValueError("fx_spread_pct no puede ser negativo")
    if resolved_slippage_pct < 0:
        raise ValueError("slippage_pct no puede ser negativo")
    if resolved_min_fee_usd < 0:
        raise ValueError("min_fee_usd no puede ser negativo")

    buy_fx_spread = (
        float(fx_spread_pct) if fx_spread_pct > 0 else cost_cfg["fx_spread_compra_pct"]
    )
    sell_fx_spread = cost_cfg["fx_spread_venta_pct"]

    if resolved_min_fee_usd > 0:
        if base_ccy == "USD":
            min_fee_base = resolved_min_fee_usd
        elif fx_pen_usd is not None and float(fx_pen_usd) > 0:
            min_fee_base = resolved_min_fee_usd / float(fx_pen_usd)
        elif min_fee_usd is not None:
            min_fee_base = resolved_min_fee_usd
        else:
            min_fee_base = 0.0
    else:
        min_fee_base = 0.0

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

        # 2. Priorizar compras con aportes nuevos hacia activos subponderados
        # (concentrando en los de mayor déficit cuando el mínimo de bróker excedería el tope).
        concentrated_buy = False
        buy_gaps = {
            t: max(0.0, norm_targets[t] * total_post_target - pos[t]) for t in all_tickers
        }
        total_buy_gap = sum(buy_gaps.values())

        def _allocate_subset(subset: list[str], total_gap: float) -> dict[str, float]:
            return {t: investable_contribution * (buy_gaps[t] / total_gap) for t in subset}

        if investable_contribution > _EPSILON and total_buy_gap > _EPSILON:
            candidates = [t for t in all_tickers if buy_gaps[t] > _EPSILON]
            chosen_alloc = _allocate_subset(candidates, total_buy_gap)
            exceeds_cap = any(
                _order_cost_pct_for_amount(
                    amt,
                    resolved_fee_pct=resolved_fee_pct,
                    min_fee_base=min_fee_base,
                    resolved_slippage_pct=resolved_slippage_pct,
                    fx_spread=buy_fx_spread,
                )
                > max_cost_pct + _EPSILON
                for amt in chosen_alloc.values()
            )
            if concentrate_orders and exceeds_cap and len(candidates) > 1:
                ranked = sorted(candidates, key=lambda t: (-buy_gaps[t], t))
                best_alloc = _allocate_subset([ranked[0]], buy_gaps[ranked[0]])
                for k in range(len(ranked), 0, -1):
                    subset = ranked[:k]
                    sub_gap = sum(buy_gaps[t] for t in subset)
                    if sub_gap <= _EPSILON:
                        continue
                    trial = _allocate_subset(subset, sub_gap)
                    if all(
                        _order_cost_pct_for_amount(
                            amt,
                            resolved_fee_pct=resolved_fee_pct,
                            min_fee_base=min_fee_base,
                            resolved_slippage_pct=resolved_slippage_pct,
                            fx_spread=buy_fx_spread,
                        )
                        <= max_cost_pct + _EPSILON
                        for amt in trial.values()
                    ):
                        best_alloc = trial
                        break
                chosen_alloc = best_alloc
                if len(chosen_alloc) < len(candidates):
                    concentrated_buy = True
            for t, amt in chosen_alloc.items():
                deltas[t] += amt
        elif investable_contribution > _EPSILON:
            candidates = [t for t in all_tickers if norm_targets[t] > _EPSILON]
            ranked = sorted(candidates, key=lambda t: (-norm_targets[t], t))
            if concentrate_orders and ranked:
                prop_costs_ok = all(
                    _order_cost_pct_for_amount(
                        investable_contribution * norm_targets[t],
                        resolved_fee_pct=resolved_fee_pct,
                        min_fee_base=min_fee_base,
                        resolved_slippage_pct=resolved_slippage_pct,
                        fx_spread=buy_fx_spread,
                    )
                    <= max_cost_pct + _EPSILON
                    for t in ranked
                )
                if not prop_costs_ok:
                    deltas[ranked[0]] += investable_contribution
                    if len(ranked) > 1:
                        concentrated_buy = True
                else:
                    for t in ranked:
                        deltas[t] += investable_contribution * norm_targets[t]
            else:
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

        if not concentrated_buy and still_breached and allow_sells and mid_total > _EPSILON:
            for t in all_tickers:
                deltas[t] = (norm_targets[t] * mid_total) - pos[t]

        post_positions = {t: max(0.0, pos[t] + deltas[t]) for t in all_tickers}

    total_post = sum(post_positions.values())
    post_weights = {
        t: (post_positions[t] / total_post if total_post > 0 else 0.0) for t in all_tickers
    }

    orders: list[RebalanceOrder] = []
    proposed_trades: list[dict[str, Any]] = []
    total_cost = 0.0

    for t in all_tickers:
        diff = deltas[t]
        if abs(diff) < 1e-6:
            continue
        action = "BUY" if diff > 0 else "SELL"
        amount = round(abs(diff), 4)
        order_cost_pct = _order_cost_pct_for_amount(
            amount,
            resolved_fee_pct=resolved_fee_pct,
            min_fee_base=min_fee_base,
            resolved_slippage_pct=resolved_slippage_pct,
            fx_spread=buy_fx_spread if action == "BUY" else sell_fx_spread,
        )
        est_cost = round(amount * order_cost_pct, 4)
        total_cost += est_cost
        within_cost_limit = order_cost_pct <= max_cost_pct + _EPSILON
        bloque = str(etf_lookup.get(t, {}).get("bloque", "nucleo"))
        orders.append(
            RebalanceOrder(
                ticker=t,
                bloque=bloque,
                action=action,
                amount_base=amount,
                estimated_cost_base=est_cost,
                cost_pct=round(order_cost_pct, 6),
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
                "cost_pct": round(order_cost_pct, 6),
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
    w_vec = np.array([norm_w.get(c, 0.0) for c in cols], dtype=float)
    exp_ret = float(np.dot(w_vec, mu.to_numpy(dtype=float)))

    if len(aligned) < 3:
        vol = 0.0
        sharpe = 0.0
        equal = round(1.0 / len(cols), 6)
        min_vol_weights = {c: equal for c in cols}
    else:
        cov = risk_models.sample_cov(aligned, frequency=252)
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


def _clean_positive_price_frame(prices: pd.DataFrame) -> pd.DataFrame:
    if prices is None or prices.empty:
        return pd.DataFrame()
    df = prices.copy()
    df.columns = [str(c).strip().upper() for c in df.columns]
    df = df.sort_index().ffill().dropna(how="any")
    valid_cols = [c for c in df.columns if (df[c] > 0).all()]
    return df[valid_cols] if valid_cols else pd.DataFrame()


def _inverse_vol_fallback(aligned: pd.DataFrame) -> dict[str, float]:
    cols = list(aligned.columns)
    if not cols:
        return {}
    if len(cols) == 1:
        return {cols[0]: 1.0}
    rets = aligned.pct_change().dropna(how="any")
    if rets.empty:
        w = round(1.0 / len(cols), 6)
        return {c: w for c in cols}
    vols = rets.std(ddof=1)
    inv_vols = {
        str(c): (1.0 / float(vols[c])) if float(vols[c]) > _EPSILON and math.isfinite(float(vols[c])) else 0.0
        for c in cols
    }
    total = sum(inv_vols.values())
    if total <= 0:
        w = round(1.0 / len(cols), 6)
        return {c: w for c in cols}
    return {c: round(v / total, 6) for c, v in inv_vols.items() if v > 0}


def compute_relative_momentum_weights(
    prices: pd.DataFrame,
    *,
    lookback: int = 60,
    top_k: int | None = None,
) -> dict[str, float]:
    """Calcula pesos causales por momentum relativo positivo sobre lookback barras."""
    if lookback < 1:
        raise ValueError(f"lookback debe ser >= 1, se recibió {lookback}")
    aligned = _clean_positive_price_frame(prices)
    if aligned.empty or len(aligned) < 2:
        return {}

    eff_lookback = min(int(lookback), len(aligned) - 1)
    mom_scores: list[tuple[str, float]] = []
    for col in aligned.columns:
        prev_px = float(aligned[col].iloc[-(eff_lookback + 1)])
        curr_px = float(aligned[col].iloc[-1])
        if prev_px <= 0 or not (math.isfinite(prev_px) and math.isfinite(curr_px)):
            continue
        ret = (curr_px / prev_px) - 1.0
        if ret > 0.0 and math.isfinite(ret):
            mom_scores.append((str(col), float(ret)))

    if not mom_scores:
        return {}

    mom_scores.sort(key=lambda item: (-item[1], item[0]))
    k = top_k if top_k is not None else max(1, math.ceil(len(aligned.columns) / 2))
    selected = mom_scores[: max(1, int(k))]
    total = sum(score for _, score in selected)
    if total <= 0:
        return {}
    return {ticker: round(score / total, 6) for ticker, score in selected}


def compute_hrp_weights(prices: pd.DataFrame) -> dict[str, float]:
    """Calcula pesos Hierarchical Risk Parity (HRP) deterministas con PyPortfolioOpt."""
    aligned = _clean_positive_price_frame(prices)
    cols = list(aligned.columns)
    if not cols or len(aligned) < 2:
        return {}
    if len(cols) == 1:
        return {cols[0]: 1.0}

    from pypfopt import HRPOpt, expected_returns

    rets = expected_returns.returns_from_prices(aligned).dropna(how="any")
    if len(rets) < 2:
        return _inverse_vol_fallback(aligned)

    try:
        hrp = HRPOpt(rets)
        hrp.optimize()
        cleaned = hrp.clean_weights()
        norm = _normalize_weights({str(k): float(v) for k, v in cleaned.items()})
        if norm and all(math.isfinite(v) for v in norm.values()):
            return {k: round(v, 6) for k, v in norm.items()}
    except Exception:
        pass
    return _inverse_vol_fallback(aligned)


def compute_black_litterman_weights(
    prices: pd.DataFrame,
    *,
    views: dict[str, float] | None = None,
    view_confidences: dict[str, float] | None = None,
    risk_free_rate: float = 0.04,
    max_weight: float = 1.0,
) -> dict[str, float]:
    """Calcula pesos Black-Litterman con shrinkage Ledoit-Wolf y PyPortfolioOpt."""
    aligned = _clean_positive_price_frame(prices)
    cols = list(aligned.columns)
    if not cols or len(aligned) < 2:
        return {}
    if len(cols) == 1:
        return {cols[0]: 1.0}

    from pypfopt import EfficientFrontier, black_litterman, risk_models

    try:
        cov = risk_models.CovarianceShrinkage(aligned, frequency=252).ledoit_wolf()
    except Exception:
        cov = risk_models.sample_cov(aligned, frequency=252)

    market_caps = pd.Series(1.0, index=cols, dtype=float)
    market_prior = black_litterman.market_implied_prior_returns(
        market_caps,
        risk_aversion=2.5,
        cov_matrix=cov,
    )

    resolved_views: dict[str, float] = {}
    conf_list: list[float] = []
    if views:
        for raw_t, raw_v in views.items():
            t = str(raw_t).strip().upper()
            if t in cols and math.isfinite(float(raw_v)):
                resolved_views[t] = float(raw_v)
                conf = float((view_confidences or {}).get(t, 0.5))
                conf_list.append(max(0.05, min(0.99, conf)))
    else:
        rets = aligned.pct_change().dropna(how="any")
        ann_mean = (rets.mean() * 252.0).clip(lower=-0.30, upper=0.30)
        for c in cols:
            prior_v = float(market_prior.get(c, 0.06))
            est_v = float(ann_mean.get(c, prior_v))
            resolved_views[c] = 0.5 * prior_v + 0.5 * est_v
            conf = float((view_confidences or {}).get(c, 0.5))
            conf_list.append(max(0.05, min(0.99, conf)))

    if not resolved_views:
        return _inverse_vol_fallback(aligned)

    try:
        bl = black_litterman.BlackLittermanModel(
            cov,
            pi=market_prior,
            absolute_views=resolved_views,
            omega="idzorek",
            view_confidences=conf_list,
        )
        ret_bl = bl.bl_returns()
        cov_bl = bl.bl_cov()
        eff_max_w = max(float(max_weight), (1.0 / len(cols)) + 1e-4)
        ef = EfficientFrontier(ret_bl, cov_bl, weight_bounds=(0.0, min(1.0, eff_max_w)))
        if float(ret_bl.max()) > float(risk_free_rate):
            try:
                ef.max_sharpe(risk_free_rate=risk_free_rate)
            except Exception:
                ef = EfficientFrontier(ret_bl, cov_bl, weight_bounds=(0.0, min(1.0, eff_max_w)))
                ef.min_volatility()
        else:
            ef.min_volatility()
        cleaned = ef.clean_weights()
        norm = _normalize_weights({str(k): float(v) for k, v in cleaned.items()})
        if norm and all(math.isfinite(v) for v in norm.values()):
            return {k: round(v, 6) for k, v in norm.items()}
    except Exception:
        pass
    return _inverse_vol_fallback(aligned)


def apply_volatility_regime_filter(
    weights: dict[str, float],
    *,
    satellite_tickers: Sequence[str],
    realized_vol: float | None = None,
    vix_level: float | None = None,
    vol_threshold: float = 0.22,
    vix_threshold: float = 25.0,
    risk_off_scale: float = 0.0,
    defensive_ticker: str | None = None,
) -> tuple[dict[str, float], bool]:
    """Escala exposición satélite hacia activo defensivo si volatilidad o VIX superan umbral."""
    if not (0.0 <= risk_off_scale <= 1.0):
        raise ValueError(f"risk_off_scale debe estar en [0, 1], se recibió {risk_off_scale}")

    vol_breach = (
        realized_vol is not None
        and math.isfinite(float(realized_vol))
        and float(realized_vol) > float(vol_threshold)
    )
    vix_breach = (
        vix_level is not None
        and math.isfinite(float(vix_level))
        and float(vix_level) > float(vix_threshold)
    )
    risk_off = bool(vol_breach or vix_breach)

    out = {str(k).upper(): max(0.0, float(v)) for k, v in weights.items() if float(v) > 0}
    if not risk_off:
        return out, False

    sat_set = {str(t).strip().upper() for t in satellite_tickers if str(t).strip()}
    freed = 0.0
    for t in list(out.keys()):
        if t in sat_set:
            kept = out[t] * float(risk_off_scale)
            freed += out[t] - kept
            if kept > _EPSILON:
                out[t] = round(kept, 6)
            else:
                out.pop(t, None)

    if defensive_ticker and freed > _EPSILON:
        def_t = str(defensive_ticker).strip().upper()
        out[def_t] = round(out.get(def_t, 0.0) + freed, 6)

    return out, True


def project_core_satellite_weights(
    core_weights: dict[str, float],
    raw_satellite_weights: dict[str, float],
    *,
    policy: dict[str, Any] | None = None,
    policy_path: str | Path | None = None,
    satellite_budget: float | None = None,
    defensive_ticker: str | None = None,
) -> tuple[dict[str, float], ValidationResult]:
    """Protege el bloque Núcleo y aplica los topes de Satélite definidos en politica.yaml."""
    cfg = policy if policy is not None else load_policy(policy_path)
    etf_lookup = _build_etf_lookup(cfg)
    bloques = cfg.get("bloques", {})
    nucleo_cfg = bloques.get("nucleo", {})
    sat_cfg = bloques.get("satelites", {})

    nucleo_min = float(nucleo_cfg.get("min", 0.70))
    nucleo_max = float(nucleo_cfg.get("max", 0.90))
    sat_max_total = float(sat_cfg.get("max_total", 0.25))
    sat_max_asset = float(sat_cfg.get("max_por_activo", 0.05))

    norm_core = _normalize_weights(core_weights)
    if not norm_core:
        raise ValueError("core_weights debe contener al menos un activo positivo.")

    requested_sat_budget = (
        float(satellite_budget)
        if satellite_budget is not None
        else min(sat_max_total, max(0.0, 1.0 - max(nucleo_min, min(nucleo_max, 0.80))))
    )
    sat_budget = min(sat_max_total, max(0.0, requested_sat_budget))
    core_target = max(nucleo_min, min(nucleo_max, 1.0 - sat_budget))
    sat_budget = min(sat_budget, max(0.0, 1.0 - core_target))

    projected: dict[str, float] = {
        t: round(w * core_target, 6) for t, w in norm_core.items()
    }

    # Asignación satélite acotada por max_por_activo con redistribución iterativa.
    core_set = set(norm_core.keys())
    clean_sat = {
        str(k).upper(): max(0.0, float(v))
        for k, v in raw_satellite_weights.items()
        if str(k).upper() not in core_set and float(v) > 0
    }
    sat_alloc: dict[str, float] = {}
    remaining = sat_budget
    pool = dict(clean_sat)

    while pool and remaining > _EPSILON:
        pool_sum = sum(pool.values())
        if pool_sum <= _EPSILON:
            break
        capped_any = False
        next_pool: dict[str, float] = {}
        for ticker, weight in pool.items():
            share = remaining * (weight / pool_sum)
            headroom = max(0.0, sat_max_asset - sat_alloc.get(ticker, 0.0))
            if share >= headroom - _EPSILON:
                sat_alloc[ticker] = round(sat_alloc.get(ticker, 0.0) + headroom, 6)
                remaining -= headroom
                capped_any = True
            else:
                next_pool[ticker] = weight
        if not capped_any:
            for ticker, weight in pool.items():
                alloc = remaining * (weight / pool_sum)
                sat_alloc[ticker] = round(sat_alloc.get(ticker, 0.0) + alloc, 6)
            remaining = 0.0
            break
        pool = next_pool

    for ticker, w in sat_alloc.items():
        if w > _EPSILON:
            projected[ticker] = round(projected.get(ticker, 0.0) + w, 6)

    sat_used = sum(sat_alloc.values())
    leftover = max(0.0, 1.0 - core_target - sat_used)
    added_to_nucleo = 0.0
    if defensive_ticker and leftover > _EPSILON:
        def_t = str(defensive_ticker).strip().upper()
        def_bloque = str(etf_lookup.get(def_t, {}).get("bloque", "liquidez"))
        if def_bloque == "nucleo":
            room = max(0.0, nucleo_max - core_target)
            add_w = min(leftover, room)
            if add_w > _EPSILON:
                projected[def_t] = round(projected.get(def_t, 0.0) + add_w, 6)
                added_to_nucleo = add_w
        elif def_bloque != "satelites":
            projected[def_t] = round(projected.get(def_t, 0.0) + leftover, 6)

    asset_ters = {
        t: float(etf_lookup[t]["ter"])
        for t in projected
        if t in etf_lookup and "ter" in etf_lookup[t]
    }
    nucleo_total = core_target + added_to_nucleo
    validation = validate_portfolio(
        policy=cfg,
        block_weights={"nucleo": round(nucleo_total, 6), "satelites": round(sat_used, 6)},
        satellite_weights=sat_alloc if sat_alloc else None,
        asset_ters=asset_ters if asset_ters else None,
    )
    return projected, validation
