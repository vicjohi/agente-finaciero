"""Backtesting histórico determinista con vectorbt (sin look-ahead bias)."""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.engine.optimizer import load_price_matrix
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
    sharpe = _to_scalar(pf.sharpe_ratio(), default=0.0)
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

    return {
        "final_value": final_val,
        "total_return": total_ret,
        "cagr": float(cagr),
        "max_drawdown": max_dd,
        "sharpe_ratio": sharpe,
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
    )


def simulate_from_market_db(
    market_db_path: str | Path,
    target_weights: dict[str, float],
    *,
    initial_cash: float = 10_000.0,
    fees: float = 0.001,
    slippage: float = 0.0005,
    policy_path: str | Path | None = None,
    rebalance_freq: str | None = None,
) -> SimulationResult:
    """Lee precios locales desde market.db en :ro y ejecuta la simulación con vectorbt."""
    policy = load_policy(policy_path)
    tickers = sorted(
        {str(t).upper() for t, w in target_weights.items() if float(w) > 0}
        | set((_resolve_benchmark_weights(policy, [etf["ticker"] for etf in policy.get("universo_etfs", [])]) or {}).keys())
    )
    prices = load_price_matrix(market_db_path, tickers=tickers)
    return simulate_portfolio(
        prices,
        target_weights,
        initial_cash=initial_cash,
        fees=fees,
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
