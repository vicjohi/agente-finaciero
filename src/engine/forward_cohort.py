"""Gestión determinista de cohortes forward-test (90-120 días) con S/ 1,500."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.db.journal import (
    create_forward_cohort,
    get_batch_sweep_results,
    get_forward_cohort,
    list_batch_sweeps,
)
from src.engine.batch_sweep import load_untruncated_price_and_fx
from src.engine.optimizer import resolve_cost_config
from src.engine.validator import DEFAULT_POLICY_PATH, load_policy

DEFAULT_TARGET_HORIZONS: tuple[int, ...] = (30, 60, 90, 120)
BASELINE_ORDER: tuple[str, ...] = (
    "BASE_PEN_CASH",
    "BASE_IB01_LIQ",
    "BASE_BENCH_80_20",
    "BASE_VWRA_100",
)


def _weights_signature(weights: dict[str, float]) -> tuple[tuple[str, float], ...]:
    return tuple(sorted((str(k).upper(), round(float(v), 3)) for k, v in (weights or {}).items()))


def select_cohort_from_sweep(
    journal_db: str | Path | None = None,
    *,
    sweep_id: int | None = None,
    horizon_days: int = 120,
    target_size: int = 24,
    exclude_tickers: Sequence[str] = ("EXUS",),
) -> tuple[int, list[dict[str, Any]]]:
    """Selecciona una cohorte estratificada deduplicada y sin tickers cortos desde un barrido."""
    resolved_sweep_id = sweep_id
    if resolved_sweep_id is None:
        sweeps = list_batch_sweeps(journal_db, limit=1)
        if not sweeps:
            raise ValueError("No hay barridos registrados en journal.db (batch_sweeps vacío).")
        resolved_sweep_id = int(sweeps[0]["id"])

    rows = get_batch_sweep_results(
        journal_db,
        resolved_sweep_id,
        horizon_days=int(horizon_days),
        limit=1000,
    )
    if not rows:
        raise ValueError(
            f"El barrido sweep_id={resolved_sweep_id} no tiene resultados para horizonte {horizon_days}d."
        )

    excluded = {str(t).strip().upper() for t in exclude_tickers if str(t).strip()}
    selected: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    used_sigs: set[tuple[tuple[str, float], ...]] = set()

    def _can_add(row: dict[str, Any], *, allow_excluded: bool = False) -> bool:
        pid = str(row["portfolio_id"])
        if pid in used_ids:
            return False
        weights = row.get("weights") or {}
        if not allow_excluded and any(t in excluded for t in weights):
            return False
        sig = _weights_signature(weights)
        if pid != "BASE_PEN_CASH" and sig in used_sigs:
            return False
        return True

    def _add(row: dict[str, Any]) -> None:
        pid = str(row["portfolio_id"])
        used_ids.add(pid)
        if pid != "BASE_PEN_CASH":
            used_sigs.add(_weights_signature(row.get("weights") or {}))
        selected.append(row)

    # 1. Baselines (hasta 4).
    by_id = {str(r["portfolio_id"]): r for r in rows}
    for b_id in BASELINE_ORDER:
        if b_id in by_id and _can_add(by_id[b_id], allow_excluded=True):
            _add(by_id[b_id])
    for r in rows:
        if r["family"] == "baseline" and _can_add(r, allow_excluded=True):
            _add(r)

    # 2. Núcleo simple (reb=0, sin EXUS, hasta 10): primero IPS 2-3 ETFs, luego IPS 4 ETFs, luego 2-3 ETFs.
    nuc_target = 10
    nuc_added = 0
    nuc_candidates = [
        r for r in rows if r["family"] == "nucleo_simple" and int(r["rebalance_days"]) == 0
    ]
    nuc_tiers = [
        [r for r in nuc_candidates if r["policy_compliant"] and 2 <= int(r["n_etfs"]) <= 3],
        [r for r in nuc_candidates if r["policy_compliant"] and int(r["n_etfs"]) == 4],
        [r for r in nuc_candidates if not r["policy_compliant"] and 2 <= int(r["n_etfs"]) <= 3],
        [r for r in nuc_candidates if r["policy_compliant"]],
    ]
    for tier in nuc_tiers:
        for r in tier:
            if nuc_added >= nuc_target or len(selected) >= target_size:
                break
            if _can_add(r):
                _add(r)
                nuc_added += 1

    # 3. Núcleo + Satélites IPS (reb=0, policy_compliant, hasta 3).
    sat_target = 3
    sat_added = 0
    for r in rows:
        if sat_added >= sat_target or len(selected) >= target_size:
            break
        if (
            r["family"] == "nucleo_satelite_ips"
            and int(r["rebalance_days"]) == 0
            and r["policy_compliant"]
            and _can_add(r)
        ):
            _add(r)
            sat_added += 1

    # 4. Dinámicas (reb=0, hasta 3, priorizando reglas distintas).
    dyn_target = 3
    dyn_added = 0
    seen_rules: set[str] = set()
    dyn_candidates = [
        r for r in rows if r["family"] == "dinamica" and int(r["rebalance_days"]) == 0
    ]
    for pass_distinct in (True, False):
        for r in dyn_candidates:
            if dyn_added >= dyn_target or len(selected) >= target_size:
                break
            parts = str(r["portfolio_id"]).split("_")
            rule_tag = "_".join(parts[:3]) if len(parts) >= 3 else str(r["portfolio_id"])
            if pass_distinct and rule_tag in seen_rules:
                continue
            if _can_add(r):
                _add(r)
                seen_rules.add(rule_tag)
                dyn_added += 1

    # 5. Exploratoria multi-rubro (reb=0, 1-3 ETFs, hasta completar target_size o 4).
    exp_added = 0
    seen_exp_tickers: set[str] = set()
    exp_candidates = [
        r
        for r in rows
        if r["family"] == "exploratoria_lab"
        and int(r["rebalance_days"]) == 0
        and 1 <= int(r["n_etfs"]) <= 3
    ]
    for pass_fresh in (True, False):
        for r in exp_candidates:
            if len(selected) >= target_size or exp_added >= 4:
                break
            tks = set((r.get("weights") or {}).keys())
            if pass_fresh and tks and tks.issubset(seen_exp_tickers):
                continue
            if _can_add(r):
                _add(r)
                seen_exp_tickers.update(tks)
                exp_added += 1

    # Relleno final si aún falta para target_size con candidatos reb=0 sin EXUS.
    if len(selected) < target_size:
        for r in rows:
            if len(selected) >= target_size:
                break
            if int(r["rebalance_days"]) == 0 and _can_add(r):
                _add(r)

    return resolved_sweep_id, selected


def init_forward_cohort(
    *,
    name: str,
    market_db: str | Path | None = None,
    journal_db: str | Path | None = None,
    sweep_id: int | None = None,
    horizon_days: int = 120,
    start_date: str | None = None,
    capital_pen: float = 1500.0,
    target_size: int = 24,
    exclude_tickers: Sequence[str] = ("EXUS",),
    fx_spread_pct: float | None = None,
    fee_pct: float | None = None,
    min_fee_usd: float | None = None,
    slippage_pct: float | None = None,
    policy_path: str | Path | None = None,
    target_horizons: Sequence[int] = DEFAULT_TARGET_HORIZONS,
    whole_shares: bool = False,
) -> dict[str, Any]:
    """Inicializa en journal.db una cohorte forward-test idempotente con precios reales."""
    if capital_pen <= 0:
        raise ValueError("capital_pen debe ser positivo.")

    resolved_policy = Path(policy_path or DEFAULT_POLICY_PATH)
    cfg = load_policy(resolved_policy) if resolved_policy.is_file() else {}
    resolved_costs = resolve_cost_config(cfg)
    fx_spread_pct = (
        float(fx_spread_pct)
        if fx_spread_pct is not None
        else float((cfg.get("fx") or {}).get("spread_compra_pct", 0.0035))
    )
    fee_pct = float(fee_pct) if fee_pct is not None else resolved_costs["fee_pct"]
    min_fee_usd = (
        float(min_fee_usd)
        if min_fee_usd is not None
        else float((cfg.get("costos") or {}).get("min_fee_usd", 1.0))
    )
    slippage_pct = (
        float(slippage_pct)
        if slippage_pct is not None
        else float((cfg.get("costos") or {}).get("slippage_pct", 0.0005))
    )

    existing = get_forward_cohort(journal_db, name)
    if existing is not None:
        return {"created": False, "cohort": existing}

    resolved_sweep_id, selected_rows = select_cohort_from_sweep(
        journal_db,
        sweep_id=sweep_id,
        horizon_days=horizon_days,
        target_size=target_size,
        exclude_tickers=exclude_tickers,
    )

    prices, fx_series, _, _ = load_untruncated_price_and_fx(
        market_db, as_of=start_date
    )
    resolved_ts = prices.index.max()
    resolved_start = resolved_ts.strftime("%Y-%m-%d")
    start_fx = float(fx_series.loc[:resolved_ts].iloc[-1])
    if start_fx <= 0:
        raise ValueError(f"FX PEN/USD inválido en {resolved_start}: {start_fx}")

    usd_gross = float(capital_pen) * start_fx
    rate = float(fee_pct) + float(slippage_pct)
    portfolios_payload: list[dict[str, Any]] = []

    for row in selected_rows:
        pid = str(row["portfolio_id"])
        weights = {str(k).upper(): float(v) for k, v in (row.get("weights") or {}).items()}
        backtest_ref = {
            "sweep_id": resolved_sweep_id,
            "horizon_days": int(row["horizon_days"]),
            "overall_rank": int(row["overall_rank"]),
            "median_return_pen": float(row["median_return_pen"]),
            "median_return_usd": float(row["median_return_usd"]),
            "median_calmar": float(row["median_calmar"]),
            "p90_max_drawdown": float(row["p90_max_drawdown"]),
        }

        if pid == "BASE_PEN_CASH":
            portfolios_payload.append(
                {
                    "portfolio_id": pid,
                    "family": row["family"],
                    "policy_compliant": bool(row["policy_compliant"]),
                    "rebalance_days": int(row["rebalance_days"]),
                    "n_etfs": 0,
                    "weights": {},
                    "entry_prices": {},
                    "shares": {},
                    "entry_cost_usd": 0.0,
                    "entry_cost_pct": 0.0,
                    "initial_invested_usd": round(usd_gross, 6),
                    "backtest_ref": backtest_ref,
                }
            )
            continue

        fx_cost = usd_gross * float(fx_spread_pct)
        cash_after_fx = max(0.0, usd_gross - fx_cost)
        entry_prices: dict[str, float] = {}
        shares: dict[str, float] = {}
        trade_fees_sum = 0.0
        invested_usd = 0.0

        for ticker, w in sorted(weights.items()):
            if ticker not in prices.columns or prices[ticker].dropna().empty:
                raise ValueError(
                    f"Ticker '{ticker}' de {pid} no tiene precios válidos <= {resolved_start}."
                )
            px = float(prices[ticker].loc[:resolved_ts].dropna().iloc[-1])
            alloc = cash_after_fx * w
            fee = min(alloc, max(alloc * rate, float(min_fee_usd))) if alloc > 0 else 0.0
            raw_sh = max(0.0, alloc - fee) / px if px > 0 else 0.0
            sh = float(math.floor(raw_sh)) if whole_shares else raw_sh
            entry_prices[ticker] = round(px, 6)
            shares[ticker] = round(sh, 8)
            trade_fees_sum += fee
            invested_usd += sh * px

        entry_cost_usd = fx_cost + trade_fees_sum
        entry_cost_pct = (entry_cost_usd / usd_gross) if usd_gross > 0 else 0.0
        residual_cash_usd = max(0.0, cash_after_fx - trade_fees_sum - invested_usd) if whole_shares else 0.0
        portfolios_payload.append(
            {
                "portfolio_id": pid,
                "family": row["family"],
                "policy_compliant": bool(row["policy_compliant"]),
                "rebalance_days": int(row["rebalance_days"]),
                "n_etfs": len(weights),
                "weights": weights,
                "entry_prices": entry_prices,
                "shares": shares,
                "entry_cost_usd": round(entry_cost_usd, 6),
                "entry_cost_pct": round(entry_cost_pct, 6),
                "initial_invested_usd": round(invested_usd, 6),
                "residual_cash_usd": round(residual_cash_usd, 6),
                "backtest_ref": backtest_ref,
            }
        )

    cost_config = {
        "fx_spread_pct": float(fx_spread_pct),
        "fee_pct": float(fee_pct),
        "min_fee_usd": float(min_fee_usd),
        "slippage_pct": float(slippage_pct),
    }
    create_forward_cohort(
        journal_db,
        name=name,
        source_sweep_id=resolved_sweep_id,
        start_date=resolved_start,
        capital_pen=float(capital_pen),
        start_fx_pen_usd=round(start_fx, 6),
        cost_config=cost_config,
        portfolios=portfolios_payload,
        target_horizons=target_horizons,
    )
    created_cohort = get_forward_cohort(journal_db, name)
    return {"created": True, "cohort": created_cohort}


def _compact_row_dict(r: dict[str, Any]) -> dict[str, Any]:
    return {
        "rk": r["live_rank"],
        "id": r["portfolio_id"],
        "fam": r["family"],
        "ips": r["policy_compliant"],
        "k": r["n_etfs"],
        "ret_pen": round(r["return_pen"], 4),
        "ret_usd": round(r["return_usd"], 4),
        "mdd": round(r["max_drawdown"], 4),
        "cost": round(r["entry_cost_pct"], 4),
        "bt_pen": (
            round(r["backtest_median_return_pen"], 4)
            if r["backtest_median_return_pen"] is not None
            else None
        ),
        "live_vs_bt": (
            round(r["live_minus_backtest_pen"], 4)
            if r["live_minus_backtest_pen"] is not None
            else None
        ),
    }


def evaluate_forward_cohort(
    name: str,
    *,
    market_db: str | Path | None = None,
    journal_db: str | Path | None = None,
    as_of: str | None = None,
) -> dict[str, Any]:
    """Evalúa en tiempo real (:ro) la cohorte en market.db y genera resumen compacto (<4 KB)."""
    cohort = get_forward_cohort(journal_db, name)
    if cohort is None:
        raise ValueError(f"No existe la cohorte '{name}' en journal.db.")

    prices, fx_series, _, _ = load_untruncated_price_and_fx(market_db, as_of=as_of)
    start_dt = pd.Timestamp(cohort["start_date"])
    end_dt = prices.index.max()
    as_of_date = end_dt.strftime("%Y-%m-%d")

    start_fx = float(cohort["start_fx_pen_usd"])
    end_fx = float(fx_series.loc[:end_dt].iloc[-1])
    fx_return_on_pen = ((start_fx / end_fx) - 1.0) if end_fx > 0 else 0.0
    capital_pen = float(cohort["capital_pen"])
    usd_gross = capital_pen * start_fx
    cost_cfg = cohort.get("cost_config") or {}
    fx_spread_pct = float(cost_cfg.get("fx_spread_pct", 0.0035))
    fee_pct = float(cost_cfg.get("fee_pct", 0.001))
    min_fee_usd = float(cost_cfg.get("min_fee_usd", 1.0))
    slippage_pct = float(cost_cfg.get("slippage_pct", 0.0005))
    sell_rate = fee_pct + slippage_pct

    raw_rows: list[dict[str, Any]] = []
    bench_ret_pen: float | None = None

    for p in cohort["portfolios"]:
        pid = str(p["portfolio_id"])
        bt_ref = p.get("backtest_ref") or {}
        bt_pen = bt_ref.get("median_return_pen")
        bt_pen_f = float(bt_pen) if bt_pen is not None else None

        if pid == "BASE_PEN_CASH":
            cur_pen = capital_pen
            cur_usd = capital_pen * end_fx
            ret_pen = 0.0
            ret_usd = ((end_fx / start_fx) - 1.0) if start_fx > 0 else 0.0
            fx_contrib_pen = -ret_usd
            mdd = 0.0
            liq_pen = capital_pen
            liq_ret_pen = 0.0
        else:
            shares: dict[str, float] = p.get("shares") or {}
            residual_cash_usd = float(p.get("residual_cash_usd", 0.0))
            entry_prices: dict[str, float] = p.get("entry_prices") or {}
            tickers = [t for t in shares if t in prices.columns]
            win_px = prices.loc[(prices.index >= start_dt) & (prices.index <= end_dt), tickers]
            if win_px.empty or len(tickers) != len(shares):
                cur_usd = float(p["initial_invested_usd"]) + residual_cash_usd
                curve_vals = np.array([cur_usd], dtype=float)
                last_px_map = {t: float(entry_prices.get(t, 0.0)) for t in shares}
            else:
                filled = win_px.copy()
                for t in tickers:
                    if pd.isna(filled[t].iloc[0]) and t in entry_prices:
                        filled.iloc[0, filled.columns.get_loc(t)] = float(entry_prices[t])
                filled = filled.ffill()
                curve_series = sum(filled[t] * float(shares[t]) for t in tickers) + residual_cash_usd
                curve_vals = curve_series.to_numpy(dtype=float)
                cur_usd = float(curve_vals[-1])
                last_px_map = {t: float(filled[t].iloc[-1]) for t in tickers}

            cur_pen = (cur_usd / end_fx) if end_fx > 0 else 0.0
            ret_usd = ((cur_usd / usd_gross) - 1.0) if usd_gross > 0 else 0.0
            ret_pen = ((cur_pen / capital_pen) - 1.0) if capital_pen > 0 else 0.0
            fx_contrib_pen = ret_pen - ret_usd
            if not win_px.empty and len(tickers) == len(shares):
                fx_curve = fx_series.reindex(filled.index).ffill().to_numpy(dtype=float)
                curve_pen = np.where(fx_curve > 0.0, curve_vals / fx_curve, 0.0)
                peaks_pen = np.maximum.accumulate(curve_pen)
                dd = np.where(peaks_pen > 0.0, (curve_pen / peaks_pen) - 1.0, 0.0)
                mdd = float(dd.min()) if dd.size else 0.0
            else:
                mdd = 0.0

            net_usd_after_sell = residual_cash_usd
            for t, sh in shares.items():
                pos_usd = last_px_map.get(t, 0.0) * float(sh)
                if pos_usd > 0:
                    sell_fee = min(pos_usd, max(pos_usd * sell_rate, min_fee_usd))
                    net_usd_after_sell += max(0.0, pos_usd - sell_fee)
            net_usd_after_fx = net_usd_after_sell * max(0.0, 1.0 - fx_spread_pct)
            liq_pen = (net_usd_after_fx / end_fx) if end_fx > 0 else 0.0
            liq_ret_pen = ((liq_pen / capital_pen) - 1.0) if capital_pen > 0 else 0.0

        if pid == "BASE_BENCH_80_20":
            bench_ret_pen = ret_pen

        raw_rows.append(
            {
                "portfolio_id": pid,
                "family": p["family"],
                "policy_compliant": bool(p["policy_compliant"]),
                "rebalance_days": int(p["rebalance_days"]),
                "n_etfs": int(p["n_etfs"]),
                "weights": p["weights"],
                "entry_cost_usd": float(p["entry_cost_usd"]),
                "entry_cost_pct": float(p["entry_cost_pct"]),
                "current_value_usd": round(cur_usd, 4),
                "current_value_pen": round(cur_pen, 4),
                "liquidation_value_pen": round(liq_pen, 4),
                "liquidation_return_pen": round(liq_ret_pen, 6),
                "return_usd": round(ret_usd, 6),
                "return_pen": round(ret_pen, 6),
                "fx_contrib_pen": round(fx_contrib_pen, 6),
                "max_drawdown": round(mdd, 6),
                "backtest_median_return_pen": round(bt_pen_f, 6) if bt_pen_f is not None else None,
                "live_minus_backtest_pen": (
                    round(ret_pen - bt_pen_f, 6) if bt_pen_f is not None else None
                ),
            }
        )

    for row in raw_rows:
        row["excess_vs_bench_pen"] = (
            round(row["return_pen"] - bench_ret_pen, 6)
            if bench_ret_pen is not None
            else None
        )
        row["excess_vs_pen_cash"] = round(row["return_pen"], 6)

    raw_rows.sort(
        key=lambda r: (-r["return_pen"], -r["max_drawdown"], r["portfolio_id"])
    )
    for idx, row in enumerate(raw_rows, start=1):
        row["live_rank"] = idx

    elapsed_days = max(0, int((end_dt - start_dt).days))
    horizons = [int(h) for h in cohort["target_horizons"]]
    completed_checkpoints = [h for h in horizons if elapsed_days >= h]
    pending_checkpoints = [h for h in horizons if elapsed_days < h]
    next_cp = pending_checkpoints[0] if pending_checkpoints else None
    days_to_next = (next_cp - elapsed_days) if next_cp is not None else 0

    by_family: dict[str, dict[str, Any]] = {}
    for fam in sorted({r["family"] for r in raw_rows}):
        sub = [r for r in raw_rows if r["family"] == fam]
        by_family[fam] = {
            "n": len(sub),
            "med_ret_pen": round(float(np.median([r["return_pen"] for r in sub])), 4),
            "med_ret_usd": round(float(np.median([r["return_usd"] for r in sub])), 4),
            "med_mdd": round(float(np.median([r["max_drawdown"] for r in sub])), 4),
            "med_cost": round(float(np.median([r["entry_cost_pct"] for r in sub])), 4),
        }

    by_n_etfs: dict[str, dict[str, Any]] = {}
    invested = [r for r in raw_rows if r["n_etfs"] > 0]
    for k in sorted({r["n_etfs"] for r in invested}):
        sub = [r for r in invested if r["n_etfs"] == k]
        by_n_etfs[str(k)] = {
            "n": len(sub),
            "med_ret_pen": round(float(np.median([r["return_pen"] for r in sub])), 4),
            "med_cost": round(float(np.median([r["entry_cost_pct"] for r in sub])), 4),
        }

    baselines = [_compact_row_dict(r) for r in raw_rows if r["family"] == "baseline"]
    top_5 = [_compact_row_dict(r) for r in raw_rows[:5]]
    bottom_3 = [_compact_row_dict(r) for r in raw_rows[-3:]]

    compact_summary: dict[str, Any] = {
        "cohort": cohort["name"],
        "sweep_id": cohort["source_sweep_id"],
        "start_date": cohort["start_date"],
        "as_of_date": as_of_date,
        "elapsed_days": elapsed_days,
        "completed_checkpoints": completed_checkpoints,
        "next_checkpoint_days": next_cp,
        "days_to_next_checkpoint": days_to_next,
        "capital_pen": capital_pen,
        "n_portfolios": len(raw_rows),
        "fx_pen_usd": {
            "start": round(start_fx, 6),
            "end": round(end_fx, 6),
            "fx_return_on_pen": round(fx_return_on_pen, 6),
        },
        "by_family": by_family,
        "by_n_etfs": by_n_etfs,
        "baselines": baselines,
        "top_5": top_5,
        "bottom_3": bottom_3,
    }
    # Garantizar presupuesto compacto (< 4 KB) para LLM local.
    if len(json.dumps(compact_summary, ensure_ascii=False)) >= 3900:
        compact_summary["top_5"] = compact_summary["top_5"][:3]
        compact_summary["bottom_3"] = compact_summary["bottom_3"][:2]

    return {
        "cohort_name": cohort["name"],
        "source_sweep_id": cohort["source_sweep_id"],
        "start_date": cohort["start_date"],
        "as_of_date": as_of_date,
        "elapsed_days": elapsed_days,
        "target_horizons": horizons,
        "completed_checkpoints": completed_checkpoints,
        "next_checkpoint_days": next_cp,
        "days_to_next_checkpoint": days_to_next,
        "capital_pen": capital_pen,
        "start_fx_pen_usd": start_fx,
        "end_fx_pen_usd": end_fx,
        "fx_return_on_pen": round(fx_return_on_pen, 6),
        "n_portfolios": len(raw_rows),
        "portfolios": raw_rows,
        "compact_summary": compact_summary,
    }


def render_forward_init_table(cohort: dict[str, Any]) -> str:
    lines = [
        f"Cohorte '{cohort['name']}' | sweep_id={cohort['source_sweep_id']} | "
        f"inicio={cohort['start_date']} | capital=S/ {cohort['capital_pen']:.2f} | "
        f"FX_PEN_USD={cohort['start_fx_pen_usd']:.6f} | carteras={len(cohort['portfolios'])}",
        f"{'#':>2} {'Cartera':<26} {'Familia':<20} {'IPS':<4} {'k':>2} {'CostoUSD':>8} {'Costo%':>7} {'Pesos'}",
    ]
    for idx, p in enumerate(cohort["portfolios"], start=1):
        w_str = ", ".join(f"{k}:{v:.1%}" for k, v in (p.get("weights") or {}).items()) or "PEN 100%"
        lines.append(
            f"{idx:>2} {p['portfolio_id']:<26} {p['family']:<20} "
            f"{'OK' if p['policy_compliant'] else 'LAB':<4} {p['n_etfs']:>2} "
            f"${p['entry_cost_usd']:>7.2f} {p['entry_cost_pct']:>6.2%} {w_str}"
        )
    return "\n".join(lines)


def render_forward_init_markdown(cohort: dict[str, Any]) -> str:
    lines = [
        f"# Cohorte Forward-Test: `{cohort['name']}`",
        "",
        f"- **Fecha de inicio:** `{cohort['start_date']}` | **Capital por cartera:** `S/ {cohort['capital_pen']:.2f}` | **FX entrada (`PEN/USD`):** `{cohort['start_fx_pen_usd']:.6f}` | **Barrido fuente:** `sweep_id={cohort['source_sweep_id']}`",
        f"- **Carteras activas:** `{len(cohort['portfolios'])}` | **Cortes objetivo (días):** `{cohort['target_horizons']}`",
        "",
        "| # | Cartera | Familia | IPS | ETFs | Costo Inicial | % Costo | Asignación |",
        "| ---: | --- | --- | :---: | ---: | ---: | ---: | --- |",
    ]
    for idx, p in enumerate(cohort["portfolios"], start=1):
        w_str = ", ".join(f"`{k}` {v:.1%}" for k, v in (p.get("weights") or {}).items()) or "`PEN` 100%"
        lines.append(
            f"| {idx} | `{p['portfolio_id']}` | {p['family']} | "
            f"{'OK' if p['policy_compliant'] else 'LAB'} | {p['n_etfs']} | "
            f"USD {p['entry_cost_usd']:.2f} | {p['entry_cost_pct']:.2%} | {w_str} |"
        )
    return "\n".join(lines)


def render_forward_table(report: dict[str, Any]) -> str:
    next_msg = (
        f"Próx. corte: Día {report['next_checkpoint_days']} (faltan {report['days_to_next_checkpoint']}d)"
        if report["next_checkpoint_days"] is not None
        else "Cortes completados"
    )
    lines = [
        f"Cohorte '{report['cohort_name']}' | {report['start_date']} -> {report['as_of_date']} "
        f"({report['elapsed_days']}d) | {next_msg}",
        f"FX PEN/USD: {report['start_fx_pen_usd']:.6f} -> {report['end_fx_pen_usd']:.6f} "
        f"(retorno FX PEN: {report['fx_return_on_pen']:+.2%})",
        f"{'Rk':>2} {'Cartera':<26} {'Familia':<20} {'IPS':<4} {'ValPEN':>8} {'RetPEN':>8} {'RetUSD':>8} {'MDD':>8} {'Costo':>7}",
    ]
    for r in report["portfolios"]:
        lines.append(
            f"{r['live_rank']:>2} {r['portfolio_id']:<26} {r['family']:<20} "
            f"{'OK' if r['policy_compliant'] else 'LAB':<4} "
            f"{r['current_value_pen']:>8.2f} {r['return_pen']:>+8.2%} {r['return_usd']:>+8.2%} "
            f"{r['max_drawdown']:>8.2%} {r['entry_cost_pct']:>7.2%}"
        )
    return "\n".join(lines)


def render_forward_markdown(report: dict[str, Any]) -> str:
    next_msg = (
        f"Día {report['next_checkpoint_days']} (faltan `{report['days_to_next_checkpoint']}` días)"
        if report["next_checkpoint_days"] is not None
        else "Todos los cortes completados"
    )
    lines = [
        f"# Reporte Forward-Test: `{report['cohort_name']}`",
        "",
        f"- **Ventana:** `{report['start_date']}` → `{report['as_of_date']}` (`{report['elapsed_days']}` días transcurridos)",
        f"- **Cortes cumplidos:** `{report['completed_checkpoints']}` | **Próximo corte:** {next_msg}",
        f"- **FX `PEN/USD`:** `{report['start_fx_pen_usd']:.6f}` → `{report['end_fx_pen_usd']:.6f}` (`{report['fx_return_on_pen']:+.2%}`)",
        "",
        "## Resumen por Familia",
        "| Familia | Carteras | Med. Ret PEN | Med. Ret USD | Med. MDD | Med. Costo |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for fam, st in report["compact_summary"]["by_family"].items():
        lines.append(
            f"| {fam} | {st['n']} | {st['med_ret_pen']:+.2%} | {st['med_ret_usd']:+.2%} | "
            f"{st['med_mdd']:.2%} | {st['med_cost']:.2%} |"
        )
    lines.extend(
        [
            "",
            "## Ranking Actual",
            "| Rk | Cartera | Familia | IPS | Valor PEN | Liq PEN | Ret PEN | Ret USD | MDD | Costo |",
            "| ---: | --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in report["portfolios"]:
        lines.append(
            f"| {r['live_rank']} | `{r['portfolio_id']}` | {r['family']} | "
            f"{'OK' if r['policy_compliant'] else 'LAB'} | S/ {r['current_value_pen']:.2f} | "
            f"S/ {r['liquidation_value_pen']:.2f} | "
            f"{r['return_pen']:+.2%} | {r['return_usd']:+.2%} | {r['max_drawdown']:.2%} | {r['entry_cost_pct']:.2%} |"
        )
    lines.extend(
        [
            "",
            "> **Nota metodológica (P3):** La entrada al cierre del mismo día es una estimación optimista (no ejecutable al mismo cierre) y `MDD` está calculado sobre la curva en `PEN`. Los ETFs domiciliados en EE. UU. del laboratorio tienen tratamiento tributario distinto a los UCITS.",
        ]
    )
    return "\n".join(lines)
