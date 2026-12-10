"""Backtesting histórico determinista con vectorbt (sin look-ahead bias)."""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.db.schema import connect_sqlite
from src.engine.optimizer import (
    apply_volatility_regime_filter,
    compute_black_litterman_weights,
    compute_hrp_weights,
    compute_relative_momentum_weights,
    load_price_matrix,
    project_core_satellite_weights,
)
from src.engine.validator import load_policy


@dataclass(frozen=True)
class SimulationResult:
    """Resultados estructurados de simulación histórica con vectorbt."""

    start_date: str
    end_date: str
    n_periods: int
    initial_cash: float
    final_value: float
    total_return: float
    cagr: float
    max_drawdown: float
    sharpe_ratio: float
    total_fees_paid: float
    fees: float
    slippage: float
    benchmark_return: float | None
    benchmark_cagr: float | None
    benchmark_max_drawdown: float | None
    excess_return: float | None
    orders_count: int
    sortino_ratio: float = 0.0
    calmar_ratio: float = 0.0


@dataclass(frozen=True)
class WalkForwardFold:
    """Resultados out-of-sample de un fold individual walk-forward."""

    fold_index: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    n_test_bars: int
    total_return: float
    cagr: float
    max_drawdown: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    total_fees_paid: float
    orders_count: int
    policy_compliant: bool


@dataclass(frozen=True)
class WalkForwardResult:
    """Resultado agregado out-of-sample de una estrategia en validación walk-forward."""

    strategy_name: str
    mode: str
    core_protected: bool
    start_date: str
    end_date: str
    n_folds: int
    n_oos_bars: int
    initial_cash: float
    final_value: float
    total_return: float
    cagr: float
    max_drawdown: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    total_fees_paid: float
    orders_count: int
    fees: float
    slippage: float
    policy_compliant: bool
    policy_alerts: tuple[str, ...]
    folds: tuple[WalkForwardFold, ...]
    latest_weights: dict[str, float]


def _to_scalar(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    arr = np.asarray(value, dtype=float).ravel()
    if arr.size == 0:
        return default
    val = float(arr[0])
    if math.isnan(val) or math.isinf(val):
        return default
    return val


def _normalize_target_dict(
    weights: dict[str, float],
    columns: list[str],
) -> dict[str, float]:
    filtered = {str(k).upper(): max(0.0, float(v)) for k, v in weights.items() if str(k).upper() in columns}
    total = sum(filtered.values())
    if total <= 0:
        return {c: 0.0 for c in columns}
    return {c: filtered.get(c, 0.0) / total for c in columns}


def build_target_weights_frame(
    prices: pd.DataFrame,
    target_weights: dict[str, float] | pd.DataFrame,
    *,
    rebalance_freq: str | None = None,
) -> pd.DataFrame:
    """Construye la matriz de pesos objetivo en los instantes de decisión t."""
    cols = [str(c).upper() for c in prices.columns]
    if isinstance(target_weights, pd.DataFrame):
        frame = target_weights.copy()
        frame.columns = [str(c).upper() for c in frame.columns]
        aligned = frame.reindex(index=prices.index, columns=cols)
        return aligned

    norm = _normalize_target_dict(target_weights, cols)
    frame = pd.DataFrame(np.nan, index=prices.index, columns=cols, dtype=float)
    if len(prices.index) == 0:
        return frame

    rebalance_positions = {0}
    if rebalance_freq:
        freq = rebalance_freq.upper()
        if freq in {"M", "ME", "MONTHLY"}:
            periods = prices.index.to_period("M")
            for i in range(1, len(periods)):
                if periods[i] != periods[i - 1]:
                    rebalance_positions.add(i)
        elif freq in {"W", "WEEKLY"}:
            periods = prices.index.to_period("W")
            for i in range(1, len(periods)):
                if periods[i] != periods[i - 1]:
                    rebalance_positions.add(i)
        elif freq in {"D", "DAILY"}:
            rebalance_positions.update(range(len(prices.index)))

    for pos in sorted(rebalance_positions):
        for c in cols:
            frame.iloc[pos, frame.columns.get_loc(c)] = norm[c]

    return frame


def _resolve_benchmark_weights(
    policy: dict[str, Any],
    available_columns: list[str],
) -> dict[str, float] | None:
    bench = policy.get("benchmark_retorno") or {}
    if not isinstance(bench, dict) or not bench:
        return None

    mapped: dict[str, float] = {}
    for raw_key, raw_w in bench.items():
        key = str(raw_key).upper()
        w = float(raw_w)
        if key in available_columns:
            mapped[key] = mapped.get(key, 0.0) + w
        elif key == "BONOS_GLOBAL":
            for proxy in ("AGGU", "IBTA", "IB01"):
                if proxy in available_columns:
                    mapped[proxy] = mapped.get(proxy, 0.0) + w
                    break

    total = sum(mapped.values())
    if total <= 0:
        return None
    return {k: v / total for k, v in mapped.items()}


def _compute_sortino_and_calmar(
    returns_arr: np.ndarray,
    *,
    cagr: float,
    max_drawdown: float,
) -> tuple[float, float]:
    clean_rets = returns_arr[np.isfinite(returns_arr)]
    sortino = 0.0
    if clean_rets.size >= 2:
        downside = np.minimum(clean_rets, 0.0)
        downside_rms = float(np.sqrt(np.mean(downside**2))) * math.sqrt(252.0)
        ann_mean = float(np.mean(clean_rets)) * 252.0
        if downside_rms > 1e-12 and math.isfinite(ann_mean):
            sortino = ann_mean / downside_rms

    calmar = 0.0
    if abs(float(max_drawdown)) > 1e-12 and math.isfinite(float(cagr)):
        calmar = float(cagr) / abs(float(max_drawdown))

    if not math.isfinite(sortino):
        sortino = 0.0
    if not math.isfinite(calmar):
        calmar = 0.0
    return float(sortino), float(calmar)


def _run_vbt_orders(
    prices: pd.DataFrame,
    decision_weights: pd.DataFrame,
    *,
    initial_cash: float,
    fees: float,
    slippage: float,
) -> dict[str, float | int]:
    import vectorbt as vbt

    # Desplazamiento obligatorio t -> t+1 para evitar sesgo de anticipación (look-ahead bias).
    exec_weights = decision_weights.shift(1)

    if int(exec_weights.notna().sum().sum()) == 0:
        return {
            "final_value": float(initial_cash),
            "total_return": 0.0,
            "cagr": 0.0,
            "max_drawdown": 0.0,
            "sharpe_ratio": 0.0,
            "sortino_ratio": 0.0,
            "calmar_ratio": 0.0,
            "total_fees_paid": 0.0,
            "orders_count": 0,
        }

    pf = vbt.Portfolio.from_orders(
        close=prices,
        size=exec_weights,
        size_type="targetpercent",
        init_cash=float(initial_cash),
        fees=float(fees),
        slippage=float(slippage),
        cash_sharing=True,
        group_by=True,
        call_seq="auto",
        freq="1D",
    )

    final_val = _to_scalar(pf.final_value(), default=float(initial_cash))
    total_ret = _to_scalar(pf.total_return(), default=0.0)
    max_dd = _to_scalar(pf.max_drawdown(), default=0.0)
    sharpe = _to_scalar(pf.sharpe_ratio(year_freq="252 days"), default=0.0)
    orders_count = int(_to_scalar(pf.orders.count(), default=0.0))

    fees_paid = 0.0
    try:
        fees_paid = _to_scalar(pf.orders.fees.sum(), default=0.0)
    except Exception:
        fees_arr = getattr(pf.orders.fees, "values", None)
        if fees_arr is not None:
            fees_paid = float(np.nansum(np.asarray(fees_arr, dtype=float)))

    # CAGR aproximado con base 252 ruedas anuales (o días calendario si el índice es DatetimeIndex).
    n_bars = max(1, len(prices) - 1)
    if isinstance(prices.index, pd.DatetimeIndex):
        days = max(1, int((prices.index[-1] - prices.index[0]).days))
        years = days / 365.25
    else:
        years = n_bars / 252.0
    cagr = ((1.0 + total_ret) ** (1.0 / years) - 1.0) if (1.0 + total_ret) > 0 and years > 0 else 0.0

    try:
        rets_arr = np.asarray(pf.returns(), dtype=float).ravel()
    except Exception:
        rets_arr = np.array([], dtype=float)
    sortino, calmar = _compute_sortino_and_calmar(
        rets_arr, cagr=float(cagr), max_drawdown=float(max_dd)
    )

    return {
        "final_value": final_val,
        "total_return": total_ret,
        "cagr": float(cagr),
        "max_drawdown": max_dd,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "calmar_ratio": calmar,
        "total_fees_paid": fees_paid,
        "orders_count": orders_count,
    }


def simulate_portfolio(
    prices: pd.DataFrame,
    target_weights: dict[str, float] | pd.DataFrame,
    *,
    initial_cash: float = 10_000.0,
    fees: float = 0.001,
    slippage: float = 0.0005,
    benchmark_weights: dict[str, float] | None = None,
    policy: dict[str, Any] | None = None,
    policy_path: str | Path | None = None,
    rebalance_freq: str | None = None,
) -> SimulationResult:
    """Simula una estrategia histórica con vectorbt incluyendo fees, slippage y benchmark."""
    if initial_cash <= 0:
        raise ValueError("initial_cash debe ser positivo")
    if fees < 0 or slippage < 0:
        raise ValueError("fees y slippage deben ser >= 0")
    if prices.empty or len(prices) < 2:
        raise ValueError("Se requieren al menos 2 fechas en prices para simular")

    clean_prices = prices.copy()
    clean_prices.columns = [str(c).upper() for c in clean_prices.columns]
    clean_prices = clean_prices.sort_index().ffill().dropna(how="any")
    if len(clean_prices) < 2:
        raise ValueError("Serie de precios alineada insuficiente para simular")

    decision_weights = build_target_weights_frame(
        clean_prices,
        target_weights,
        rebalance_freq=rebalance_freq,
    )
    main_stats = _run_vbt_orders(
        clean_prices,
        decision_weights,
        initial_cash=initial_cash,
        fees=fees,
        slippage=slippage,
    )

    cfg = policy
    if cfg is None and benchmark_weights is None:
        try:
            cfg = load_policy(policy_path)
        except FileNotFoundError:
            cfg = None

    resolved_bench = benchmark_weights
    if resolved_bench is None and cfg is not None:
        resolved_bench = _resolve_benchmark_weights(cfg, list(clean_prices.columns))

    bench_ret: float | None = None
    bench_cagr: float | None = None
    bench_dd: float | None = None
    excess_ret: float | None = None

    if resolved_bench:
        bench_frame = build_target_weights_frame(
            clean_prices,
            resolved_bench,
            rebalance_freq=rebalance_freq,
        )
        bench_stats = _run_vbt_orders(
            clean_prices,
            bench_frame,
            initial_cash=initial_cash,
            fees=fees,
            slippage=slippage,
        )
        bench_ret = round(float(bench_stats["total_return"]), 6)
        bench_cagr = round(float(bench_stats["cagr"]), 6)
        bench_dd = round(float(bench_stats["max_drawdown"]), 6)
        excess_ret = round(float(main_stats["total_return"]) - float(bench_stats["total_return"]), 6)

    start_str = str(clean_prices.index[0])[:10]
    end_str = str(clean_prices.index[-1])[:10]

    return SimulationResult(
        start_date=start_str,
        end_date=end_str,
        n_periods=int(len(clean_prices)),
        initial_cash=float(initial_cash),
        final_value=round(float(main_stats["final_value"]), 4),
        total_return=round(float(main_stats["total_return"]), 6),
        cagr=round(float(main_stats["cagr"]), 6),
        max_drawdown=round(float(main_stats["max_drawdown"]), 6),
        sharpe_ratio=round(float(main_stats["sharpe_ratio"]), 6),
        total_fees_paid=round(float(main_stats["total_fees_paid"]), 4),
        fees=float(fees),
        slippage=float(slippage),
        benchmark_return=bench_ret,
        benchmark_cagr=bench_cagr,
        benchmark_max_drawdown=bench_dd,
        excess_return=excess_ret,
        orders_count=int(main_stats["orders_count"]),
        sortino_ratio=round(float(main_stats["sortino_ratio"]), 6),
        calmar_ratio=round(float(main_stats["calmar_ratio"]), 6),
    )


def generate_walk_forward_splits(
    index: pd.Index,
    *,
    train_window: int = 126,
    test_window: int = 42,
    step: int | None = None,
    expanding: bool = False,
) -> list[tuple[Any, Any, Any, Any]]:
    """Genera particiones walk-forward estrictamente causales (train_end < test_start)."""
    if train_window < 2:
        raise ValueError(f"train_window debe ser >= 2, se recibió {train_window}")
    if test_window < 2:
        raise ValueError(f"test_window debe ser >= 2, se recibió {test_window}")

    n = len(index)
    if n < train_window + test_window:
        raise ValueError(
            f"Historia insuficiente para walk-forward: se requieren >= {train_window + test_window} "
            f"barras y solo hay {n}."
        )

    stride = int(step if step is not None else test_window)
    if stride < 1:
        raise ValueError(f"step debe ser >= 1, se recibió {stride}")

    splits: list[tuple[Any, Any, Any, Any]] = []
    pos = int(train_window)
    while pos + test_window <= n:
        train_start_pos = 0 if expanding else (pos - train_window)
        train_end_pos = pos - 1
        test_start_pos = pos
        test_end_pos = pos + test_window - 1
        splits.append(
            (
                index[train_start_pos],
                index[train_end_pos],
                index[test_start_pos],
                index[test_end_pos],
            )
        )
        pos += stride

    return splits


def _rebalance_positions(index: pd.Index, rebalance_freq: str | None) -> set[int]:
    positions = {0}
    if not rebalance_freq:
        return positions
    freq = rebalance_freq.strip().upper()
    if freq in {"M", "ME", "MONTHLY"} and hasattr(index, "to_period"):
        periods = index.to_period("M")
        for i in range(1, len(periods)):
            if periods[i] != periods[i - 1]:
                positions.add(i)
    elif freq in {"W", "WEEKLY"} and hasattr(index, "to_period"):
        periods = index.to_period("W")
        for i in range(1, len(periods)):
            if periods[i] != periods[i - 1]:
                positions.add(i)
    elif freq in {"D", "DAILY"}:
        positions.update(range(len(index)))
    return positions


def _compute_causal_satellite_weights(
    strategy_name: str,
    train_sat_prices: pd.DataFrame,
    *,
    vix_level: float | None,
    defensive_ticker: str | None,
    momentum_lookback: int,
    vol_threshold: float,
    vix_threshold: float,
    views: dict[str, float] | None,
) -> dict[str, float]:
    sat_cols = list(train_sat_prices.columns)
    if not sat_cols:
        return {}

    if strategy_name == "momentum_relativo":
        return compute_relative_momentum_weights(train_sat_prices, lookback=momentum_lookback)
    if strategy_name == "hrp":
        return compute_hrp_weights(train_sat_prices)
    if strategy_name == "black_litterman":
        return compute_black_litterman_weights(train_sat_prices, views=views)
    if strategy_name == "vol_vix_regime":
        base_sat = compute_hrp_weights(train_sat_prices)
        sat_rets = train_sat_prices.pct_change().dropna(how="any").mean(axis=1)
        realized_vol = (
            float(sat_rets.tail(20).std(ddof=1) * math.sqrt(252.0))
            if len(sat_rets) >= 5
            else 0.0
        )
        filtered, _ = apply_volatility_regime_filter(
            base_sat,
            satellite_tickers=sat_cols,
            realized_vol=realized_vol,
            vix_level=vix_level,
            vol_threshold=vol_threshold,
            vix_threshold=vix_threshold,
            risk_off_scale=0.0,
            defensive_ticker=defensive_ticker,
        )
        return filtered

    raise ValueError(f"Estrategia desconocida para torneo: {strategy_name!r}")


def run_walk_forward_backtest(
    prices: pd.DataFrame,
    strategy_name: str,
    *,
    core_weights: dict[str, float],
    satellite_tickers: Sequence[str],
    policy: dict[str, Any] | None = None,
    policy_path: str | Path | None = None,
    defensive_ticker: str | None = None,
    vix_series: pd.Series | None = None,
    mode: str = "core_satellite",
    train_window: int = 126,
    test_window: int = 42,
    step: int | None = None,
    expanding: bool = False,
    initial_cash: float = 10_000.0,
    fees: float = 0.001,
    slippage: float = 0.0005,
    rebalance_freq: str = "M",
    momentum_lookback: int = 60,
    vol_threshold: float = 0.22,
    vix_threshold: float = 25.0,
    views: dict[str, float] | None = None,
) -> WalkForwardResult:
    """Ejecuta backtesting walk-forward out-of-sample neto de costos y sin look-ahead bias."""
    if initial_cash <= 0:
        raise ValueError("initial_cash debe ser positivo")
    if fees < 0 or slippage < 0:
        raise ValueError("fees y slippage deben ser >= 0")

    norm_mode = mode.strip().lower()
    if norm_mode not in {"core_satellite", "lab_only"}:
        raise ValueError(f"mode inválido: {mode!r}. Use 'core_satellite' o 'lab_only'.")

    cfg = policy if policy is not None else load_policy(policy_path)
    clean_prices = prices.copy()
    clean_prices.columns = [str(c).strip().upper() for c in clean_prices.columns]
    clean_prices = clean_prices.sort_index().ffill().dropna(how="any")
    cols = list(clean_prices.columns)

    splits = generate_walk_forward_splits(
        clean_prices.index,
        train_window=train_window,
        test_window=test_window,
        step=step,
        expanding=expanding,
    )

    norm_vix: pd.Series | None = None
    if vix_series is not None and not vix_series.empty:
        norm_vix = vix_series.copy()
        norm_vix.index = pd.to_datetime(norm_vix.index)
        norm_vix = norm_vix.sort_index().dropna()

    sat_cols = [str(t).strip().upper() for t in satellite_tickers if str(t).strip().upper() in cols]
    def_ticker = (
        str(defensive_ticker).strip().upper()
        if defensive_ticker and str(defensive_ticker).strip().upper() in cols
        else None
    )
    bench_weights = _resolve_benchmark_weights(cfg, cols) or core_weights

    pos_by_label = {label: idx for idx, label in enumerate(clean_prices.index)}
    first_anchor_pos = pos_by_label[splits[0][1]]  # 1 barra antes de test_start del primer fold
    last_test_pos = pos_by_label[splits[-1][3]]
    oos_prices = clean_prices.iloc[first_anchor_pos : last_test_pos + 1]

    decision_weights = pd.DataFrame(np.nan, index=oos_prices.index, columns=cols, dtype=float)
    rebal_positions = _rebalance_positions(clean_prices.index, rebalance_freq)
    fold_anchors = {pos_by_label[tr_e] for _, tr_e, _, _ in splits}
    decision_positions = sorted(
        p for p in (rebal_positions | fold_anchors)
        if first_anchor_pos <= p < last_test_pos
    )

    core_protected = norm_mode == "core_satellite" and strategy_name != "no_hacer_nada"
    policy_alerts: list[str] = []
    fold_compliance: dict[int, bool] = {idx: True for idx in range(len(splits))}
    latest_weights: dict[str, float] = {}

    if strategy_name != "no_hacer_nada":
        for pos in decision_positions:
            dt_label = clean_prices.index[pos]
            win_start_pos = 0 if expanding else max(0, pos - train_window + 1)
            train_slice = clean_prices.iloc[win_start_pos : pos + 1]

            vix_level: float | None = None
            if norm_vix is not None:
                dt_ts = pd.Timestamp(dt_label)
                vix_past = norm_vix[norm_vix.index <= dt_ts]
                if not vix_past.empty:
                    vix_level = float(vix_past.iloc[-1])

            if strategy_name == "benchmark_politica":
                target_w = _normalize_target_dict(bench_weights, cols)
                is_compliant = True
            else:
                raw_sat = _compute_causal_satellite_weights(
                    strategy_name,
                    train_slice[sat_cols] if sat_cols else pd.DataFrame(index=train_slice.index),
                    vix_level=vix_level,
                    defensive_ticker=def_ticker,
                    momentum_lookback=momentum_lookback,
                    vol_threshold=vol_threshold,
                    vix_threshold=vix_threshold,
                    views=views,
                )
                if norm_mode == "core_satellite":
                    projected, val = project_core_satellite_weights(
                        core_weights,
                        raw_sat,
                        policy=cfg,
                        defensive_ticker=def_ticker,
                    )
                    target_w = {c: projected.get(c, 0.0) for c in cols}
                    is_compliant = bool(val.approved)
                    if not val.approved:
                        for alert in val.alerts:
                            if alert.message not in policy_alerts:
                                policy_alerts.append(alert.message)
                else:
                    if not raw_sat and def_ticker:
                        target_w = {c: (1.0 if c == def_ticker else 0.0) for c in cols}
                    else:
                        target_w = _normalize_target_dict(raw_sat, cols)
                    is_compliant = False

            for fold_idx, (_, tr_e, _, te_e) in enumerate(splits):
                if pos_by_label[tr_e] <= pos < pos_by_label[te_e] and not is_compliant:
                    fold_compliance[fold_idx] = False

            for c in cols:
                decision_weights.loc[dt_label, c] = target_w.get(c, 0.0)
            latest_weights = {c: round(target_w.get(c, 0.0), 6) for c in cols if target_w.get(c, 0.0) > 0}

    overall_stats = _run_vbt_orders(
        oos_prices,
        decision_weights,
        initial_cash=initial_cash,
        fees=fees,
        slippage=slippage,
    )

    fold_results: list[WalkForwardFold] = []
    for idx, (tr_s, tr_e, te_s, te_e) in enumerate(splits):
        fold_prices = clean_prices.loc[tr_e:te_e]
        fold_decisions = decision_weights.loc[tr_e:te_e]
        f_stats = _run_vbt_orders(
            fold_prices,
            fold_decisions,
            initial_cash=initial_cash,
            fees=fees,
            slippage=slippage,
        )
        n_test_bars = pos_by_label[te_e] - pos_by_label[te_s] + 1
        fold_results.append(
            WalkForwardFold(
                fold_index=idx + 1,
                train_start=str(tr_s)[:10],
                train_end=str(tr_e)[:10],
                test_start=str(te_s)[:10],
                test_end=str(te_e)[:10],
                n_test_bars=int(n_test_bars),
                total_return=round(float(f_stats["total_return"]), 6),
                cagr=round(float(f_stats["cagr"]), 6),
                max_drawdown=round(float(f_stats["max_drawdown"]), 6),
                sharpe_ratio=round(float(f_stats["sharpe_ratio"]), 6),
                sortino_ratio=round(float(f_stats["sortino_ratio"]), 6),
                calmar_ratio=round(float(f_stats["calmar_ratio"]), 6),
                total_fees_paid=round(float(f_stats["total_fees_paid"]), 4),
                orders_count=int(f_stats["orders_count"]),
                policy_compliant=fold_compliance[idx] if norm_mode == "core_satellite" else False,
            )
        )

    overall_compliant = (
        all(f.policy_compliant for f in fold_results)
        if norm_mode == "core_satellite"
        else False
    )
    return WalkForwardResult(
        strategy_name=strategy_name,
        mode=norm_mode,
        core_protected=core_protected,
        start_date=str(splits[0][2])[:10],
        end_date=str(splits[-1][3])[:10],
        n_folds=len(fold_results),
        n_oos_bars=int(last_test_pos - first_anchor_pos),
        initial_cash=float(initial_cash),
        final_value=round(float(overall_stats["final_value"]), 4),
        total_return=round(float(overall_stats["total_return"]), 6),
        cagr=round(float(overall_stats["cagr"]), 6),
        max_drawdown=round(float(overall_stats["max_drawdown"]), 6),
        sharpe_ratio=round(float(overall_stats["sharpe_ratio"]), 6),
        sortino_ratio=round(float(overall_stats["sortino_ratio"]), 6),
        calmar_ratio=round(float(overall_stats["calmar_ratio"]), 6),
        total_fees_paid=round(float(overall_stats["total_fees_paid"]), 4),
        orders_count=int(overall_stats["orders_count"]),
        fees=float(fees),
        slippage=float(slippage),
        policy_compliant=overall_compliant,
        policy_alerts=tuple(policy_alerts),
        folds=tuple(fold_results),
        latest_weights=latest_weights,
    )


def to_base_prices(
    prices_usd: pd.DataFrame,
    fx_pen_usd: pd.Series,
) -> pd.DataFrame:
    """Convierte matriz de precios USD a PEN (price_usd / fx_pen_usd) usando ffill sin backfill."""
    if prices_usd.empty:
        raise ValueError("prices_usd no puede estar vacío.")
    if fx_pen_usd is None or fx_pen_usd.empty:
        raise ValueError("fx_pen_usd no puede estar vacío.")

    px = prices_usd.copy()
    px.index = pd.to_datetime(px.index)
    px = px.sort_index()

    fx = fx_pen_usd.copy()
    fx.index = pd.to_datetime(fx.index)
    fx = fx.sort_index().astype(float)
    fx = fx[np.isfinite(fx) & (fx > 0)]
    if fx.empty:
        raise ValueError("fx_pen_usd no contiene observaciones positivas válidas.")

    # Solo ffill hacia adelante; nunca bfill para evitar look-ahead bias cambiario.
    aligned_fx = fx.reindex(px.index).ffill()
    valid_mask = aligned_fx.notna() & (aligned_fx > 0)
    converted = px.loc[valid_mask].div(aligned_fx.loc[valid_mask], axis=0)
    if len(converted) < 2:
        raise ValueError("Serie FX PEN/USD insuficiente tras alinear fechas sin backfill.")
    return converted


def _load_fx_pen_usd_series(
    market_db_path: str | Path,
    *,
    end_date: str | None = None,
) -> pd.Series:
    """Carga la serie histórica PEN -> USD desde market.db en modo :ro."""
    date_filter = "AND date <= ?" if end_date else ""
    params_direct: tuple[Any, ...] = (str(end_date)[:10],) if end_date else ()

    with connect_sqlite(market_db_path, read_only=True) as conn:
        rows = conn.execute(
            f"""
            SELECT date, rate
            FROM fx_rates
            WHERE base_currency = 'PEN' AND quote_currency = 'USD' {date_filter}
            ORDER BY date ASC
            """,
            params_direct,
        ).fetchall()
        inverted = False
        if not rows:
            rows = conn.execute(
                f"""
                SELECT date, rate
                FROM fx_rates
                WHERE base_currency = 'USD' AND quote_currency = 'PEN' {date_filter}
                ORDER BY date ASC
                """,
                params_direct,
            ).fetchall()
            inverted = True

    if not rows:
        raise ValueError("No hay tipo de cambio PEN/USD en market.db (fx_rates).")

    dates: list[str] = []
    rates: list[float] = []
    for r in rows:
        val = float(r["rate"])
        if val <= 0:
            continue
        dates.append(str(r["date"])[:10])
        rates.append((1.0 / val) if inverted else val)

    if not rates:
        raise ValueError("La serie PEN/USD en market.db no tiene valores positivos.")
    return pd.Series(rates, index=pd.to_datetime(dates), dtype=float)


def simulate_from_market_db(
    market_db_path: str | Path,
    target_weights: dict[str, float],
    *,
    initial_cash: float = 10_000.0,
    fees: float = 0.001,
    slippage: float = 0.0005,
    policy_path: str | Path | None = None,
    rebalance_freq: str | None = None,
    denominate: str = "USD",
    fx_spread_pct: float = 0.0,
) -> SimulationResult:
    """Lee precios locales desde market.db en :ro y ejecuta la simulación con vectorbt."""
    norm_denom = str(denominate or "USD").strip().upper()
    if norm_denom not in {"USD", "PEN"}:
        raise ValueError(f"denominate inválido: {denominate!r}. Use 'USD' o 'PEN'.")
    if fx_spread_pct < 0:
        raise ValueError("fx_spread_pct debe ser >= 0")

    policy = load_policy(policy_path)
    tickers = sorted(
        {str(t).upper() for t, w in target_weights.items() if float(w) > 0}
        | set((_resolve_benchmark_weights(policy, [etf["ticker"] for etf in policy.get("universo_etfs", [])]) or {}).keys())
    )
    prices = load_price_matrix(market_db_path, tickers=tickers)
    effective_fees = float(fees)
    if norm_denom == "PEN":
        fx_series = _load_fx_pen_usd_series(market_db_path)
        prices = to_base_prices(prices, fx_series)
        effective_fees += float(fx_spread_pct)
    return simulate_portfolio(
        prices,
        target_weights,
        initial_cash=initial_cash,
        fees=effective_fees,
        slippage=slippage,
        policy=policy,
        rebalance_freq=rebalance_freq,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Simulación histórica determinista con vectorbt desde market.db."
    )
    parser.add_argument(
        "--market-db",
        default="/data/market/market.db",
        help="Ruta a market.db en modo solo lectura.",
    )
    parser.add_argument(
        "--policy",
        default="config/politica.yaml",
        help="Ruta a config/politica.yaml.",
    )
    parser.add_argument("--initial-cash", type=float, default=10_000.0)
    parser.add_argument("--fees", type=float, default=0.001)
    parser.add_argument("--slippage", type=float, default=0.0005)
    parser.add_argument("--rebalance-freq", default="M")
    parser.add_argument("--denominate", choices=["USD", "PEN"], default="USD")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    result = simulate_from_market_db(
        args.market_db,
        target_weights={"VWRA": 0.80, "AGGU": 0.20},
        initial_cash=args.initial_cash,
        fees=args.fees,
        slippage=args.slippage,
        policy_path=args.policy,
        rebalance_freq=args.rebalance_freq,
        denominate=args.denominate,
    )
    print(
        "[simulator] "
        f"{result.start_date}..{result.end_date} "
        f"final={result.final_value:.2f} ret={result.total_return:.2%} "
        f"dd={result.max_drawdown:.2%} sharpe={result.sharpe_ratio:.2f} "
        f"fees={result.total_fees_paid:.2f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
