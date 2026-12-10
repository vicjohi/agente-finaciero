"""Motor determinista de barrido estratificado multi-ventana (S/ 1,500 en datos reales)."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.db.journal import create_batch_sweep
from src.db.schema import connect_sqlite, resolve_market_db_path
from src.db.timescale import load_sector_catalog
from src.engine.optimizer import project_core_satellite_weights, resolve_cost_config
from src.engine.simulator import (
    _compute_sortino_and_calmar,
    _resolve_benchmark_weights,
)
from src.engine.validator import load_policy, validate_portfolio

DEFAULT_POLICY_PATH = Path("config/politica.yaml")
DEFAULT_RUBROS_PATH = Path("config/rubros.yaml")
DEFAULT_HORIZONS: tuple[int, ...] = (90, 120)


@dataclass(frozen=True)
class PortfolioSpec:
    """Especificación determinista de una cartera candidata en el barrido."""

    portfolio_id: str
    family: str
    rebalance_days: int
    weights: dict[str, float]
    dynamic_rule: str | None = None
    candidate_tickers: tuple[str, ...] = ()
    universe_scope: str = "static"
    policy_compliant: bool = False


@dataclass(frozen=True)
class BatchSweepPortfolioResult:
    """Métricas agregadas anti-overfitting para (cartera, horizonte)."""

    portfolio_id: str
    family: str
    horizon_days: int
    policy_compliant: bool
    n_etfs: int
    rebalance_days: int
    weights: dict[str, float]
    n_windows: int
    median_return_pen: float
    median_return_usd: float
    median_fx_contrib_pen: float
    median_cagr_usd: float
    median_calmar: float
    median_sortino: float
    p90_max_drawdown: float
    win_rate_vs_benchmark: float
    win_rate_vs_pen_cash: float
    median_total_cost_pct: float
    composite_score: float
    overall_rank: int


@dataclass(frozen=True)
class BatchSweepReport:
    """Reporte completo determinista del barrido estratificado de carteras."""

    sweep_id: int | None
    capital_pen: float
    horizons: tuple[int, ...]
    n_portfolios: int
    n_evaluations: int
    start_date: str
    end_date: str
    config: dict[str, Any]
    summary: dict[str, Any]
    summary_markdown: str
    results: tuple[BatchSweepPortfolioResult, ...]


def load_untruncated_price_and_fx(
    market_db: str | Path | None = None,
    *,
    as_of: str | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.Series | None, dict[str, Any]]:
    """Carga precios sin truncar la historia larga por tickers recientes y alinea FX PEN/USD."""
    resolved_market = resolve_market_db_path(market_db)
    if not resolved_market.is_file():
        raise FileNotFoundError(f"No existe market.db en '{resolved_market}'.")

    as_of_clause = "AND date <= ?" if as_of else ""
    as_of_params: tuple[Any, ...] = (str(as_of)[:10],) if as_of else ()

    with connect_sqlite(resolved_market, read_only=True) as conn:
        px_rows = conn.execute(
            f"""
            SELECT date, ticker, COALESCE(adj_close, close) AS px
            FROM prices_daily
            WHERE 1=1 {as_of_clause}
            ORDER BY date ASC, ticker ASC
            """,
            as_of_params,
        ).fetchall()
        if not px_rows:
            raise ValueError("prices_daily no contiene precios válidos para el barrido.")

        fx_rows = conn.execute(
            f"""
            SELECT date, rate
            FROM fx_rates
            WHERE upper(base_currency) = 'PEN' AND upper(quote_currency) = 'USD' {as_of_clause}
            ORDER BY date ASC
            """,
            as_of_params,
        ).fetchall()
        if not fx_rows:
            raise ValueError("fx_rates no contiene serie PEN/USD para el barrido.")

        tables = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        vix_rows: list[Any] = []
        if "exogenous_series" in tables:
            vix_rows = conn.execute(
                f"""
                SELECT date, value FROM exogenous_series
                WHERE series_id = 'VIXCLS' {as_of_clause}
                ORDER BY date ASC
                """,
                as_of_params,
            ).fetchall()

        event_count = 0
        if "event_catalysts" in tables:
            event_count = int(
                conn.execute("SELECT COUNT(*) FROM event_catalysts").fetchone()[0]
            )

        meta_tickers: set[str] = set()
        if "etf_metadata" in tables:
            meta_tickers = {
                str(r[0]).strip().upper()
                for r in conn.execute("SELECT ticker FROM etf_metadata").fetchall()
            }

    px_df = pd.DataFrame(
        [{"date": r["date"], "ticker": str(r["ticker"]).upper(), "px": float(r["px"])} for r in px_rows]
    )
    px_df["date"] = pd.to_datetime(px_df["date"])
    matrix = px_df.pivot(index="date", columns="ticker", values="px").sort_index()
    matrix = matrix.where(matrix > 0)

    # Rellenar huecos internos hacia adelante SOLO desde la primera fecha real de cada ticker.
    for col in matrix.columns:
        first_idx = matrix[col].first_valid_index()
        if first_idx is not None:
            matrix.loc[first_idx:, col] = matrix.loc[first_idx:, col].ffill()

    fx_df = pd.DataFrame(
        [{"date": r["date"], "rate": float(r["rate"])} for r in fx_rows]
    )
    fx_df["date"] = pd.to_datetime(fx_df["date"])
    fx_raw = fx_df.drop_duplicates("date").set_index("date")["rate"].sort_index()
    fx_series = fx_raw.reindex(matrix.index).ffill()
    valid_fx_mask = fx_series.notna()
    matrix = matrix.loc[valid_fx_mask]
    fx_series = fx_series.loc[valid_fx_mask]
    if matrix.empty:
        raise ValueError("No hay fechas de precios cubiertas por fx_rates (PEN/USD) sin bfill.")

    vix_series: pd.Series | None = None
    if vix_rows:
        vix_df = pd.DataFrame(
            [{"date": r["date"], "val": float(r["val"] if "val" in r.keys() else r["value"])} for r in vix_rows]
        )
        vix_df["date"] = pd.to_datetime(vix_df["date"])
        vix_series = vix_df.drop_duplicates("date").set_index("date")["val"].sort_index()

    global_min_dt = matrix.index.min()
    short_history_tickers: dict[str, dict[str, Any]] = {}
    for col in sorted(matrix.columns):
        first_idx = matrix[col].first_valid_index()
        if first_idx is not None and (first_idx - global_min_dt).days > 30:
            short_history_tickers[col] = {
                "first_date": first_idx.strftime("%Y-%m-%d"),
                "n_rows": int(matrix[col].notna().sum()),
            }

    missing_metadata = sorted(set(matrix.columns) - meta_tickers)
    data_caveats = {
        "short_history_tickers": short_history_tickers,
        "vix_available": bool(vix_series is not None and not vix_series.empty),
        "vix_fallback": "realized_vol_20d_proxy" if vix_series is None else "fred_vixcls",
        "event_catalysts_count": event_count,
        "missing_metadata_tickers": missing_metadata,
        "total_tickers_in_prices": int(len(matrix.columns)),
    }
    return matrix, fx_series, vix_series, data_caveats


def _build_policy_etf_lookup(policy: dict[str, Any]) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    for item in policy.get("universo_etfs", []) or []:
        t = str(item.get("ticker", "")).strip().upper()
        if t:
            lookup[t] = dict(item)
    return lookup


def _is_weights_policy_compliant(
    weights: dict[str, float],
    policy: dict[str, Any],
    etf_lookup: dict[str, dict[str, Any]],
) -> bool:
    if not weights:
        return False
    clean = {str(k).upper(): float(v) for k, v in weights.items() if float(v) > 1e-9}
    if not clean:
        return False

    if any(t not in etf_lookup for t in clean):
        return False

    nucleo_w = sum(w for t, w in clean.items() if etf_lookup[t].get("bloque") == "nucleo")
    sat_w = sum(w for t, w in clean.items() if etf_lookup[t].get("bloque") == "satelites")
    sat_weights = {t: w for t, w in clean.items() if etf_lookup[t].get("bloque") == "satelites"}
    asset_ters = {t: float(etf_lookup[t].get("ter", 0.0)) for t in clean}

    res = validate_portfolio(
        policy=policy,
        asset_weights=clean,
        block_weights={"nucleo": nucleo_w, "satelites": sat_w},
        satellite_weights=sat_weights if sat_weights else None,
        asset_ters=asset_ters,
    )
    return bool(res.approved)


def _round_and_normalize_weights(raw: dict[str, float]) -> dict[str, float]:
    positive = {str(k).upper(): float(v) for k, v in raw.items() if float(v) > 1e-9}
    total = sum(positive.values())
    if total <= 0:
        return {}
    return {k: round(v / total, 6) for k, v in sorted(positive.items())}


def generate_stratified_portfolios(
    available_tickers: Sequence[str],
    policy: dict[str, Any],
    rubros_catalog: dict[str, Any] | None = None,
    *,
    n_portfolios: int = 400,
    seed: int = 42,
) -> list[PortfolioSpec]:
    """Genera carteras estratificadas en 5 familias cubriendo IPS y 9 rubros."""
    if n_portfolios < 4:
        raise ValueError("n_portfolios debe ser al menos 4 para incluir los baselines.")

    avail = sorted({str(t).strip().upper() for t in available_tickers if str(t).strip()})
    avail_set = set(avail)
    etf_lookup = _build_policy_etf_lookup(policy)
    rng = np.random.default_rng(int(seed))

    nucleo_pool = [
        t for t, meta in etf_lookup.items() if meta.get("bloque") == "nucleo" and t in avail_set
    ]
    sat_pool = [
        t for t, meta in etf_lookup.items() if meta.get("bloque") == "satelites" and t in avail_set
    ]
    liq_ticker = "IB01" if "IB01" in avail_set else None
    reb_choices = (0, 60, 30)

    specs: list[PortfolioSpec] = []

    # 1. Controles (Baselines).
    specs.append(
        PortfolioSpec(
            portfolio_id="BASE_PEN_CASH",
            family="baseline",
            rebalance_days=0,
            weights={},
            policy_compliant=False,
        )
    )
    if liq_ticker:
        specs.append(
            PortfolioSpec(
                portfolio_id="BASE_IB01_LIQ",
                family="baseline",
                rebalance_days=0,
                weights={liq_ticker: 1.0},
                policy_compliant=_is_weights_policy_compliant({liq_ticker: 1.0}, policy, etf_lookup),
            )
        )
    bench_w = _resolve_benchmark_weights(policy, avail) or (
        {"VWRA": 0.8, "AGGU": 0.2} if {"VWRA", "AGGU"}.issubset(avail_set) else {}
    )
    if bench_w:
        specs.append(
            PortfolioSpec(
                portfolio_id="BASE_BENCH_80_20",
                family="baseline",
                rebalance_days=0,
                weights=_round_and_normalize_weights(bench_w),
                policy_compliant=_is_weights_policy_compliant(bench_w, policy, etf_lookup),
            )
        )
    if "VWRA" in avail_set:
        specs.append(
            PortfolioSpec(
                portfolio_id="BASE_VWRA_100",
                family="baseline",
                rebalance_days=0,
                weights={"VWRA": 1.0},
                policy_compliant=_is_weights_policy_compliant({"VWRA": 1.0}, policy, etf_lookup),
            )
        )

    specs = specs[:n_portfolios]
    rem = max(0, n_portfolios - len(specs))
    if rem == 0:
        return specs

    n_nuc_simple = round(rem * 0.20)
    n_nuc_sat = round(rem * 0.45)
    n_dyn = round(rem * 0.15)
    n_exp = max(0, rem - n_nuc_simple - n_nuc_sat - n_dyn)

    seen_signatures: set[tuple[str, tuple[tuple[str, float], ...], int]] = set()

    def _register(spec: PortfolioSpec) -> bool:
        sig = (
            spec.dynamic_rule or "static",
            tuple(sorted((k, round(v, 4)) for k, v in spec.weights.items())),
            spec.rebalance_days,
        )
        if spec.dynamic_rule is None and sig in seen_signatures:
            return False
        seen_signatures.add(sig)
        specs.append(spec)
        return True

    # 2. Núcleo simple (2-4 ETFs núcleo, mitad con IB01 para cumplir nucleo <= 0.90).
    for i in range(n_nuc_simple):
        for attempt in range(25):
            if not nucleo_pool:
                break
            k = int(rng.integers(2, min(4, len(nucleo_pool)) + 1)) if len(nucleo_pool) >= 2 else 1
            chosen = list(rng.choice(nucleo_pool, size=k, replace=False))
            reb = int(reb_choices[(i + attempt) % len(reb_choices)])
            raw_dir = rng.dirichlet(np.ones(k) * 1.8)
            use_liq = bool(liq_ticker and (i % 2 == 0))
            if use_liq:
                nuc_total = float(rng.uniform(0.75, 0.89))
                w_map = {t: float(raw_dir[j]) * nuc_total for j, t in enumerate(chosen)}
                w_map[liq_ticker] = 1.0 - sum(w_map.values())
            else:
                w_map = {t: float(raw_dir[j]) for j, t in enumerate(chosen)}
            w_norm = _round_and_normalize_weights(w_map)
            compliant = _is_weights_policy_compliant(w_norm, policy, etf_lookup)
            spec = PortfolioSpec(
                portfolio_id=f"NUC_SIMPLE_{i + 1:03d}",
                family="nucleo_simple",
                rebalance_days=reb,
                weights=w_norm,
                policy_compliant=compliant,
            )
            if _register(spec) or attempt == 24:
                if spec not in specs:
                    specs.append(spec)
                break

    # 3. Núcleo + Satélites IPS (estrictamente dentro de politica.yaml).
    for i in range(n_nuc_sat):
        for attempt in range(30):
            if not nucleo_pool:
                break
            k_nuc = int(rng.integers(2, min(3, len(nucleo_pool)) + 1)) if len(nucleo_pool) >= 2 else 1
            chosen_nuc = list(rng.choice(nucleo_pool, size=k_nuc, replace=False))
            nuc_dir = rng.dirichlet(np.ones(k_nuc) * 2.0)

            sat_w_map: dict[str, float] = {}
            if sat_pool:
                max_k_sat = min(4, len(sat_pool))
                min_k_sat = min(2, max_k_sat)
                k_sat = int(rng.integers(min_k_sat, max_k_sat + 1))
                chosen_sat = list(rng.choice(sat_pool, size=k_sat, replace=False))
                sat_max_each = float((policy.get("bloques") or {}).get("satelites", {}).get("max_por_activo", 0.05))
                sat_max_tot = float((policy.get("bloques") or {}).get("satelites", {}).get("max_total", 0.25))
                for st in chosen_sat:
                    sat_w_map[str(st)] = float(rng.uniform(0.025, min(sat_max_each, 0.05)))
                s_sum = sum(sat_w_map.values())
                if s_sum > min(sat_max_tot, 0.20):
                    scale = min(sat_max_tot, 0.20) / s_sum
                    sat_w_map = {t: v * scale for t, v in sat_w_map.items()}
            sat_total = sum(sat_w_map.values())

            # Mantener núcleo en [0.75, 0.90]; si sat_total < 0.10, rellenar diferencia con IB01.
            nuc_target = float(rng.uniform(max(0.75, 0.80 - 0.02), min(0.89, 1.0 - sat_total)))
            liq_rem = max(0.0, 1.0 - nuc_target - sat_total)
            if liq_rem > 1e-4 and liq_ticker is None:
                nuc_target = 1.0 - sat_total

            w_map = {t: float(nuc_dir[j]) * nuc_target for j, t in enumerate(chosen_nuc)}
            w_map.update(sat_w_map)
            if liq_rem > 1e-4 and liq_ticker:
                w_map[liq_ticker] = liq_rem

            w_norm = _round_and_normalize_weights(w_map)
            compliant = _is_weights_policy_compliant(w_norm, policy, etf_lookup)
            reb = int(reb_choices[(i + attempt) % len(reb_choices)])
            spec = PortfolioSpec(
                portfolio_id=f"NUC_SAT_IPS_{i + 1:03d}",
                family="nucleo_satelite_ips",
                rebalance_days=reb,
                weights=w_norm,
                policy_compliant=compliant,
            )
            if compliant and (_register(spec) or attempt == 29):
                if spec not in specs:
                    specs.append(spec)
                break
            if attempt == 29:
                specs.append(spec)

    # 4. Dinámicas causales (momentum_60d, inv_vol_60d, vol_regime_20d) mitad IPS y mitad lab.
    dyn_rules = ("momentum_60d", "inv_vol_60d", "vol_regime_20d")
    core_sat_universe = tuple(
        sorted(t for t in avail if t in etf_lookup)
    ) or tuple(avail)
    lab_universe = tuple(avail)
    for i in range(n_dyn):
        rule = dyn_rules[i % len(dyn_rules)]
        is_core_scope = (i % 2 == 0)
        scope = "core_satellite" if is_core_scope else "lab_9_rubros"
        cand = core_sat_universe if is_core_scope else lab_universe
        reb = int(reb_choices[i % len(reb_choices)])
        specs.append(
            PortfolioSpec(
                portfolio_id=f"DYN_{rule.upper()}_{'IPS' if is_core_scope else 'LAB'}_{i + 1:03d}",
                family="dinamica",
                rebalance_days=reb,
                weights={},
                dynamic_rule=rule,
                candidate_tickers=cand,
                universe_scope=scope,
                policy_compliant=is_core_scope,
            )
        )

    # 5. Exploratorias multi-rubro cubriendo los 9 rubros de config/rubros.yaml.
    rubros_dict = (rubros_catalog or {}).get("rubros") or {}
    rubro_tickers: list[tuple[str, list[str]]] = []
    for r_id, r_meta in sorted(rubros_dict.items()):
        if not isinstance(r_meta, dict):
            continue
        tks = [
            str(t).strip().upper()
            for t in (r_meta.get("etfs_investigacion") or [])
            if str(t).strip().upper() in avail_set
        ]
        if tks:
            rubro_tickers.append((str(r_id), tks))

    n_etf_choices = (1, 2, 3, 5, 8)
    for i in range(n_exp):
        for attempt in range(25):
            reb = int(reb_choices[(i + attempt) % len(reb_choices)])
            target_k = int(n_etf_choices[(i + attempt) % len(n_etf_choices)])
            target_k = min(target_k, len(avail))
            if rubro_tickers and i < len(rubro_tickers) * 2:
                _, r_tks = rubro_tickers[i % len(rubro_tickers)]
                base_pick = [str(rng.choice(r_tks))]
                others = [t for t in avail if t not in base_pick]
                extra_k = min(max(0, target_k - 1), len(others))
                extra = list(rng.choice(others, size=extra_k, replace=False)) if extra_k > 0 else []
                chosen = base_pick + extra
            else:
                chosen = list(rng.choice(avail, size=target_k, replace=False))

            raw_dir = rng.dirichlet(np.ones(len(chosen)) * 1.4)
            w_norm = _round_and_normalize_weights({t: float(raw_dir[j]) for j, t in enumerate(chosen)})
            compliant = _is_weights_policy_compliant(w_norm, policy, etf_lookup)
            spec = PortfolioSpec(
                portfolio_id=f"EXP_LAB_{i + 1:03d}",
                family="exploratoria_lab",
                rebalance_days=reb,
                weights=w_norm,
                policy_compliant=compliant,
            )
            if _register(spec) or attempt == 24:
                if spec not in specs:
                    specs.append(spec)
                break

    return specs[:n_portfolios]


def _compute_dynamic_weights_before_start(
    rule: str,
    *,
    prices_hist: pd.DataFrame,
    candidate_tickers: Sequence[str],
    universe_scope: str,
    policy: dict[str, Any],
    etf_lookup: dict[str, dict[str, Any]],
    vix_series: pd.Series | None,
    start_dt: pd.Timestamp,
) -> tuple[dict[str, float], bool]:
    """Calcula pesos dinámicos usando EXCLUSIVAMENTE historia < start_dt (sin look-ahead)."""
    valid_cols = [
        c for c in candidate_tickers
        if c in prices_hist.columns and prices_hist[c].dropna().shape[0] >= 21
    ]
    if not valid_cols:
        return {}, False

    sub = prices_hist[valid_cols].dropna(how="any")
    if len(sub) < 21:
        sub = prices_hist[valid_cols].dropna(axis=1, how="any")
    if sub.empty or len(sub) < 21:
        return {}, False

    rets = sub.pct_change().dropna(how="all").fillna(0.0)
    if rets.empty:
        return {}, False

    lookback = min(60, len(sub) - 1)
    if rule == "momentum_60d":
        mom = (sub.iloc[-1] / sub.iloc[-1 - lookback]) - 1.0
        pos = mom.clip(lower=0.0)
        if float(pos.sum()) <= 1e-12:
            top_cols = list(mom.sort_values(ascending=False).index[: min(3, len(mom))])
            raw_w = {c: 1.0 / len(top_cols) for c in top_cols}
        else:
            top = pos.sort_values(ascending=False).iloc[: min(6, len(pos))]
            raw_w = {str(c): float(v / top.sum()) for c, v in top.items() if float(v) > 0}
    elif rule == "inv_vol_60d":
        vol = rets.iloc[-lookback:].std(ddof=1).replace(0.0, np.nan).dropna()
        if vol.empty:
            raw_w = {str(c): 1.0 / len(sub.columns) for c in sub.columns}
        else:
            inv = 1.0 / vol
            top = inv.sort_values(ascending=False).iloc[: min(8, len(inv))]
            raw_w = {str(c): float(v / top.sum()) for c, v in top.items()}
    else:  # vol_regime_20d
        vol20 = rets.iloc[-min(20, len(rets)) :].std(ddof=1).replace(0.0, np.nan).dropna()
        ann_vol_univ = float(vol20.mean() * math.sqrt(252.0)) if not vol20.empty else 0.0
        high_vol = ann_vol_univ > 0.22
        if vix_series is not None and not vix_series.empty:
            vix_prev = vix_series.loc[vix_series.index < start_dt]
            if not vix_prev.empty:
                high_vol = float(vix_prev.iloc[-1]) > 25.0

        vol = rets.iloc[-lookback:].std(ddof=1).replace(0.0, np.nan).dropna()
        inv = (1.0 / vol) if not vol.empty else pd.Series(1.0, index=sub.columns)
        inv = inv / inv.sum()
        raw_w = {str(c): float(v) for c, v in inv.items()}
        if high_vol:
            defensive = "IB01" if "IB01" in sub.columns else ("AGGU" if "AGGU" in sub.columns else None)
            if defensive:
                scaled = {c: v * 0.5 for c, v in raw_w.items()}
                scaled[defensive] = scaled.get(defensive, 0.0) + 0.5
                raw_w = scaled

    if universe_scope == "core_satellite":
        core_weights = {
            c: w for c, w in raw_w.items() if etf_lookup.get(c, {}).get("bloque") == "nucleo"
        }
        raw_sat_weights = {
            c: w for c, w in raw_w.items() if etf_lookup.get(c, {}).get("bloque") == "satelites"
        }
        def_t = "IB01" if "IB01" in sub.columns else None
        if not core_weights:
            core_avail = [c for c in sub.columns if etf_lookup.get(c, {}).get("bloque") == "nucleo"]
            if core_avail:
                core_weights = {c: 1.0 / len(core_avail) for c in core_avail}
        if core_weights:
            projected, _ = project_core_satellite_weights(
                core_weights,
                raw_sat_weights,
                policy=policy,
                defensive_ticker=def_t,
            )
            # Ajustar si nucleo > 0.90 (politica.yaml) pasando exceso a IB01 cuando existe.
            nuc_sum = sum(w for t, w in projected.items() if etf_lookup.get(t, {}).get("bloque") == "nucleo")
            if nuc_sum > 0.90 and def_t == "IB01":
                excess = nuc_sum - 0.85
                scale = 0.85 / nuc_sum
                adj = {
                    t: (w * scale if etf_lookup.get(t, {}).get("bloque") == "nucleo" else w)
                    for t, w in projected.items()
                }
                adj["IB01"] = adj.get("IB01", 0.0) + excess
                raw_w = adj
            else:
                raw_w = projected

    w_norm = _round_and_normalize_weights(raw_w)
    compliant = _is_weights_policy_compliant(w_norm, policy, etf_lookup)
    return w_norm, compliant


def _simulate_window_with_costs(
    px_window: np.ndarray,
    col_indices: list[int],
    weights_vec: np.ndarray,
    *,
    capital_pen: float,
    fx_window: np.ndarray,
    rebalance_indices: Sequence[int],
    actual_cal_days: float,
    fx_spread_pct: float,
    fee_pct: float,
    min_fee_usd: float,
    slippage_pct: float,
    whole_shares: bool = False,
) -> dict[str, float]:
    fx_start = float(fx_window[0])
    fx_end = float(fx_window[-1])
    usd_gross = capital_pen * fx_start
    fx_cost_usd = usd_gross * fx_spread_pct
    cash_usd = max(0.0, usd_gross - fx_cost_usd)

    sub_px = px_window[:, col_indices]
    p0 = sub_px[0]
    allocs = cash_usd * weights_vec
    rate = fee_pct + slippage_pct
    init_fees = np.where(allocs > 0.0, np.minimum(allocs, np.maximum(allocs * rate, min_fee_usd)), 0.0)
    raw_shares = np.where(p0 > 0.0, np.maximum(0.0, allocs - init_fees) / p0, 0.0)
    shares = np.floor(raw_shares) if whole_shares else raw_shares
    residual_cash_usd = (
        max(0.0, cash_usd - float(init_fees.sum()) - float((shares * p0).sum()))
        if whole_shares
        else 0.0
    )
    total_cost_usd = fx_cost_usd + float(init_fees.sum())

    n_bars = sub_px.shape[0]
    curve_usd = np.empty(n_bars, dtype=float)
    reb_points = [idx for idx in rebalance_indices if 0 < idx < n_bars - 1]

    if not reb_points:
        curve_usd[:] = (sub_px @ shares) + residual_cash_usd
    else:
        prev_i = 0
        for reb_i in reb_points:
            curve_usd[prev_i : reb_i + 1] = (sub_px[prev_i : reb_i + 1] @ shares) + residual_cash_usd
            p_reb = sub_px[reb_i]
            cur_vals = shares * p_reb
            port_val = float(cur_vals.sum()) + residual_cash_usd
            if port_val > 1e-6:
                targets = port_val * weights_vec
                deltas = np.abs(targets - cur_vals)
                reb_fees = np.where(
                    deltas >= 1.0,
                    np.maximum(deltas * rate, min_fee_usd),
                    0.0,
                )
                fee_sum = min(port_val * 0.99, float(reb_fees.sum()))
                total_cost_usd += fee_sum
                net_val = max(0.0, port_val - fee_sum)
                raw_reb_shares = np.where(p_reb > 0.0, (net_val * weights_vec) / p_reb, 0.0)
                shares = np.floor(raw_reb_shares) if whole_shares else raw_reb_shares
                residual_cash_usd = (
                    max(0.0, net_val - float((shares * p_reb).sum())) if whole_shares else 0.0
                )
            prev_i = reb_i + 1
        if prev_i < n_bars:
            curve_usd[prev_i:] = (sub_px[prev_i:] @ shares) + residual_cash_usd

    final_usd = float(curve_usd[-1])
    ret_usd = (final_usd / usd_gross) - 1.0 if usd_gross > 0 else 0.0
    final_pen = final_usd / fx_end if fx_end > 0 else 0.0
    ret_pen = (final_pen / capital_pen) - 1.0 if capital_pen > 0 else 0.0
    fx_contrib_pen = ret_pen - ret_usd

    curve_pen = np.where(fx_window > 0.0, curve_usd / fx_window, 0.0)
    peaks_pen = np.maximum.accumulate(curve_pen)
    dd_pen = np.where(peaks_pen > 0.0, (curve_pen / peaks_pen) - 1.0, 0.0)
    mdd_pen = float(dd_pen.min()) if dd_pen.size else 0.0

    daily_rets_pen = np.diff(curve_pen) / np.where(curve_pen[:-1] > 0.0, curve_pen[:-1], 1.0)
    years = max(1.0 / 365.25, actual_cal_days / 365.25)
    cagr_usd = ((max(1e-9, final_usd) / max(1e-9, usd_gross)) ** (1.0 / years)) - 1.0
    cagr_pen = ((max(1e-9, final_pen) / max(1e-9, capital_pen)) ** (1.0 / years)) - 1.0
    sortino_pen, calmar_pen = _compute_sortino_and_calmar(
        daily_rets_pen, cagr=cagr_pen, max_drawdown=mdd_pen
    )

    return {
        "return_pen": ret_pen,
        "return_usd": ret_usd,
        "fx_contrib_pen": fx_contrib_pen,
        "cagr_usd": cagr_usd,
        "max_drawdown": mdd_pen,
        "sortino": sortino_pen,
        "calmar": calmar_pen,
        "total_cost_pct": (total_cost_usd / usd_gross) if usd_gross > 0 else 0.0,
    }


def _dense_rank_values(values: list[tuple[str, float]], *, reverse: bool) -> dict[str, int]:
    ordered = sorted(values, key=lambda item: (-item[1] if reverse else item[1], item[0]))
    ranks: dict[str, int] = {}
    prev: float | None = None
    cur = 0
    for idx, (pid, val) in enumerate(ordered, start=1):
        if prev is None or abs(val - prev) > 1e-9:
            cur = idx
            prev = val
        ranks[pid] = cur
    return ranks


def _build_windows_for_horizon(
    dates: pd.DatetimeIndex,
    *,
    horizon_days: int,
    step_days: int,
) -> list[tuple[int, int, float]]:
    if len(dates) < 10:
        return []
    min_dt = dates[0]
    max_dt = dates[-1]
    windows: list[tuple[int, int, float]] = []
    cur_dt = min_dt
    min_bars = max(15, horizon_days // 3)

    while cur_dt + timedelta(days=horizon_days) <= max_dt:
        target_end = cur_dt + timedelta(days=horizon_days)
        s_idx = int(dates.searchsorted(cur_dt, side="left"))
        e_idx = int(dates.searchsorted(target_end, side="right")) - 1
        if 0 <= s_idx < e_idx < len(dates) and (e_idx - s_idx + 1) >= min_bars:
            cal_days = float((dates[e_idx] - dates[s_idx]).days)
            if not windows or (s_idx, e_idx) != (windows[-1][0], windows[-1][1]):
                windows.append((s_idx, e_idx, max(1.0, cal_days)))
        cur_dt = cur_dt + timedelta(days=max(1, int(step_days)))
    return windows


def distill_sweep_summary(
    results: Sequence[BatchSweepPortfolioResult],
    *,
    capital_pen: float,
    horizons: Sequence[int],
    n_portfolios: int,
    n_evaluations: int,
    start_date: str,
    end_date: str,
    data_caveats: dict[str, Any],
    cost_config: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    """Destila el resumen estadístico agregado (sin miles de corridas) para RAG y usuario."""
    by_horizon: dict[str, Any] = {}
    friction_by_n_etfs: dict[str, Any] = {}
    friction_by_rebalance: dict[str, Any] = {}
    suggested_finalists: dict[str, list[dict[str, Any]]] = {}

    for h in horizons:
        h_rows = [r for r in results if r.horizon_days == int(h)]
        if not h_rows:
            continue

        # Resumen por familia.
        fam_summary: dict[str, dict[str, Any]] = {}
        for fam in sorted({r.family for r in h_rows}):
            f_rows = [r for r in h_rows if r.family == fam]
            fam_summary[fam] = {
                "count": len(f_rows),
                "median_return_pen": round(float(np.median([r.median_return_pen for r in f_rows])), 6),
                "median_return_usd": round(float(np.median([r.median_return_usd for r in f_rows])), 6),
                "median_calmar": round(float(np.median([r.median_calmar for r in f_rows])), 4),
                "median_p90_mdd": round(float(np.median([r.p90_max_drawdown for r in f_rows])), 6),
                "median_cost_pct": round(float(np.median([r.median_total_cost_pct for r in f_rows])), 6),
                "median_win_vs_bench": round(float(np.median([r.win_rate_vs_benchmark for r in f_rows])), 4),
                "median_win_vs_pen_cash": round(float(np.median([r.win_rate_vs_pen_cash for r in f_rows])), 4),
            }

        top_ips = [r for r in h_rows if r.policy_compliant][:10]
        top_all = h_rows[:10]
        top_dyn = [r for r in h_rows if r.family == "dinamica"][:5]
        top_lab = [r for r in h_rows if r.family == "exploratoria_lab"][:5]
        baselines = [r for r in h_rows if r.family == "baseline"]

        by_horizon[str(h)] = {
            "portfolios_evaluated": len(h_rows),
            "by_family": fam_summary,
            "top_ips_compliant": [asdict(r) for r in top_ips[:5]],
            "top_overall": [asdict(r) for r in top_all[:5]],
            "baselines": [asdict(r) for r in baselines],
        }

        if str(h) not in suggested_finalists:
            chosen_ids: set[str] = set()
            finalists: list[dict[str, Any]] = []
            for bucket in (baselines, top_ips[:10], top_dyn, top_lab):
                for item in bucket:
                    if item.portfolio_id not in chosen_ids:
                        chosen_ids.add(item.portfolio_id)
                        finalists.append(
                            {
                                "portfolio_id": item.portfolio_id,
                                "family": item.family,
                                "policy_compliant": item.policy_compliant,
                                "overall_rank": item.overall_rank,
                                "rebalance_days": item.rebalance_days,
                                "weights": item.weights,
                            }
                        )
            suggested_finalists[str(h)] = finalists

        # Fricción por número de ETFs y por frecuencia de rebalanceo (excluyendo PEN_CASH).
        invested = [r for r in h_rows if r.n_etfs > 0]
        n_etf_stats: dict[str, dict[str, Any]] = {}
        for k in sorted({r.n_etfs for r in invested}):
            sub = [r for r in invested if r.n_etfs == k]
            n_etf_stats[str(k)] = {
                "count": len(sub),
                "median_total_cost_pct": round(float(np.median([r.median_total_cost_pct for r in sub])), 6),
                "median_return_pen": round(float(np.median([r.median_return_pen for r in sub])), 6),
            }
        friction_by_n_etfs[str(h)] = n_etf_stats

        reb_stats: dict[str, dict[str, Any]] = {}
        for rb in sorted({r.rebalance_days for r in invested}):
            sub = [r for r in invested if r.rebalance_days == rb]
            reb_stats[str(rb)] = {
                "count": len(sub),
                "median_total_cost_pct": round(float(np.median([r.median_total_cost_pct for r in sub])), 6),
                "median_return_pen": round(float(np.median([r.median_return_pen for r in sub])), 6),
            }
        friction_by_rebalance[str(h)] = reb_stats

    summary = {
        "schema_version": 1,
        "capital_pen": float(capital_pen),
        "horizons": [int(h) for h in horizons],
        "n_portfolios": int(n_portfolios),
        "n_evaluations": int(n_evaluations),
        "start_date": start_date,
        "end_date": end_date,
        "cost_config": cost_config,
        "data_caveats": data_caveats,
        "by_horizon": by_horizon,
        "friction_by_n_etfs": friction_by_n_etfs,
        "friction_by_rebalance": friction_by_rebalance,
        "suggested_forward_finalists": suggested_finalists,
    }

    lines = [
        f"# Barrido Estratificado S/ {capital_pen:.0f} ({start_date} -> {end_date})",
        "",
        f"- **Carteras evaluadas:** {n_portfolios} | **Evaluaciones totales (carteras × ventanas):** {n_evaluations}",
        f"- **Horizontes (días calendario):** {', '.join(str(h) for h in horizons)}",
        f"- **Fricción modelada:** FX spread `{cost_config['fx_spread_pct']:.2%}`, comisión `{cost_config['fee_pct']:.2%}` (mín. `${cost_config['min_fee_usd']:.2f}`/orden), slippage `{cost_config['slippage_pct']:.2%}`",
        "",
    ]

    for h in horizons:
        h_data = by_horizon.get(str(h))
        if not h_data:
            continue
        lines.append(f"## Horizonte {h} días")
        lines.append("| Familia | Carteras | Med. Ret PEN | Med. Ret USD | Calmar | p90 MaxDD | Costo Med. | Win vs 80/20 | Win vs PEN |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for fam, st in h_data["by_family"].items():
            lines.append(
                f"| {fam} | {st['count']} | {st['median_return_pen']:+.2%} | "
                f"{st['median_return_usd']:+.2%} | {st['median_calmar']:.2f} | "
                f"{st['median_p90_mdd']:.2%} | {st['median_cost_pct']:.2%} | "
                f"{st['median_win_vs_bench']:.1%} | {st['median_win_vs_pen_cash']:.1%} |"
            )
        lines.append("")
        lines.append(f"### Top 5 IPS-Compliant ({h}d)")
        for item in h_data["top_ips_compliant"]:
            w_desc = ", ".join(f"{k}:{v:.1%}" for k, v in item["weights"].items())
            lines.append(
                f"- **#{item['overall_rank']} {item['portfolio_id']}** ({item['family']}, reb={item['rebalance_days']}d): "
                f"Ret PEN `{item['median_return_pen']:+.2%}`, Ret USD `{item['median_return_usd']:+.2%}`, "
                f"Calmar `{item['median_calmar']:.2f}`, p90 MDD `{item['p90_max_drawdown']:.2%}`, "
                f"Costo `{item['median_total_cost_pct']:.2%}` | [{w_desc}]"
            )
        lines.append("")

        f_etf = friction_by_n_etfs.get(str(h), {})
        if f_etf:
            lines.append(
                f"### Fricción de S/ {capital_pen:.0f} por N° ETFs ({h}d): "
                + " | ".join(
                    f"`{k} ETFs`: costo `{v['median_total_cost_pct']:.2%}` (ret PEN `{v['median_return_pen']:+.2%}`)"
                    for k, v in f_etf.items()
                )
            )
        f_reb = friction_by_rebalance.get(str(h), {})
        if f_reb:
            lines.append(
                f"### Fricción por Rebalanceo ({h}d): "
                + " | ".join(
                    f"`cada {k}d`: costo `{v['median_total_cost_pct']:.2%}` (ret PEN `{v['median_return_pen']:+.2%}`)"
                    for k, v in f_reb.items()
                )
            )
        lines.append("")

    return summary, "\n".join(lines).strip()


def run_batch_sweep(
    prices: pd.DataFrame,
    fx_pen_usd: pd.Series,
    *,
    policy: dict[str, Any] | None = None,
    policy_path: str | Path | None = None,
    rubros_catalog: dict[str, Any] | None = None,
    rubros_path: str | Path | None = None,
    vix_series: pd.Series | None = None,
    data_caveats: dict[str, Any] | None = None,
    capital_pen: float = 1500.0,
    horizons: Sequence[int] = DEFAULT_HORIZONS,
    n_portfolios: int = 400,
    step_days: int = 63,
    fx_spread_pct: float | None = None,
    fee_pct: float | None = None,
    min_fee_usd: float | None = None,
    slippage_pct: float | None = None,
    seed: int = 42,
    journal_db: str | Path | None = None,
    persist: bool = True,
    whole_shares: bool = False,
) -> BatchSweepReport:
    """Ejecuta el barrido estratificado sobre datos históricos reales (0 tokens LLM)."""
    if capital_pen <= 0:
        raise ValueError("capital_pen debe ser positivo.")
    if not horizons:
        raise ValueError("horizons no puede estar vacío.")

    cfg = policy if policy is not None else load_policy(policy_path or DEFAULT_POLICY_PATH)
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
    r_path = Path(rubros_path or DEFAULT_RUBROS_PATH)
    catalog = (
        rubros_catalog
        if rubros_catalog is not None
        else (load_sector_catalog(r_path) if r_path.is_file() else {})
    )
    etf_lookup = _build_policy_etf_lookup(cfg)

    clean_prices = prices.sort_index().copy()
    clean_prices.columns = [str(c).strip().upper() for c in clean_prices.columns]
    clean_fx = fx_pen_usd.reindex(clean_prices.index).ffill()
    valid_fx_mask = clean_fx.notna()
    clean_prices = clean_prices.loc[valid_fx_mask]
    clean_fx = clean_fx.loc[valid_fx_mask]
    if clean_prices.empty:
        raise ValueError("No hay fechas con tipo de cambio FX PEN/USD disponible.")
    dates = clean_prices.index
    ticker_to_col = {col: idx for idx, col in enumerate(clean_prices.columns)}
    px_arr = clean_prices.to_numpy(dtype=float)
    fx_arr = clean_fx.to_numpy(dtype=float)

    specs = generate_stratified_portfolios(
        list(clean_prices.columns),
        cfg,
        catalog,
        n_portfolios=int(n_portfolios),
        seed=int(seed),
    )

    all_results: list[BatchSweepPortfolioResult] = []
    total_evaluations = 0

    for raw_h in horizons:
        h_days = int(raw_h)
        windows = _build_windows_for_horizon(dates, horizon_days=h_days, step_days=int(step_days))
        if not windows:
            continue

        # Precalcular métricas de BENCH_80_20 por ventana para win_rate_vs_benchmark.
        bench_spec = next((s for s in specs if s.portfolio_id == "BASE_BENCH_80_20"), None)
        bench_ret_pen_by_win: dict[int, float] = {}
        if bench_spec and bench_spec.weights:
            b_cols = [ticker_to_col[t] for t in bench_spec.weights if t in ticker_to_col]
            b_w = np.array([bench_spec.weights[t] for t in bench_spec.weights if t in ticker_to_col], dtype=float)
            for w_idx, (s_idx, e_idx, cal_days) in enumerate(windows):
                sub_px = px_arr[s_idx : e_idx + 1, :][:, b_cols]
                if not np.isnan(sub_px).any():
                    res_b = _simulate_window_with_costs(
                        px_arr[s_idx : e_idx + 1, :],
                        b_cols,
                        b_w,
                        capital_pen=capital_pen,
                        fx_window=fx_arr[s_idx : e_idx + 1],
                        rebalance_indices=(),
                        actual_cal_days=cal_days,
                        fx_spread_pct=fx_spread_pct,
                        fee_pct=fee_pct,
                        min_fee_usd=min_fee_usd,
                        slippage_pct=slippage_pct,
                        whole_shares=whole_shares,
                    )
                    bench_ret_pen_by_win[w_idx] = res_b["return_pen"]

        # Precalcular índices de rebalanceo para cada (w_idx, reb_days).
        reb_cache: dict[tuple[int, int], list[int]] = {}
        for reb_d in sorted({s.rebalance_days for s in specs if s.rebalance_days > 0}):
            for w_idx, (s_idx, e_idx, _) in enumerate(windows):
                w_dates = dates[s_idx : e_idx + 1]
                r_idxs: list[int] = []
                next_dt = w_dates[0] + timedelta(days=reb_d)
                for local_i in range(1, len(w_dates) - 1):
                    if w_dates[local_i] >= next_dt:
                        r_idxs.append(local_i)
                        next_dt = w_dates[local_i] + timedelta(days=reb_d)
                reb_cache[(w_idx, reb_d)] = r_idxs

        # Precalcular pesos dinámicos por (rule, scope, w_idx) para no recalcular repetido.
        dyn_cache: dict[tuple[str, str, int], tuple[dict[str, float], bool]] = {}
        for spec in specs:
            if spec.dynamic_rule:
                for w_idx, (s_idx, _, _) in enumerate(windows):
                    key = (spec.dynamic_rule, spec.universe_scope, w_idx)
                    if key not in dyn_cache:
                        hist_slice = clean_prices.iloc[:s_idx]
                        dyn_cache[key] = _compute_dynamic_weights_before_start(
                            spec.dynamic_rule,
                            prices_hist=hist_slice,
                            candidate_tickers=spec.candidate_tickers,
                            universe_scope=spec.universe_scope,
                            policy=cfg,
                            etf_lookup=etf_lookup,
                            vix_series=vix_series,
                            start_dt=dates[s_idx],
                        )

        horizon_raw: list[dict[str, Any]] = []
        for spec in specs:
            win_metrics: list[dict[str, float]] = []
            win_vs_bench: list[bool] = []
            last_weights = dict(spec.weights)
            all_windows_compliant = spec.policy_compliant

            for w_idx, (s_idx, e_idx, cal_days) in enumerate(windows):
                if spec.portfolio_id == "BASE_PEN_CASH":
                    fx_s = float(fx_arr[s_idx])
                    fx_e = float(fx_arr[e_idx])
                    ret_usd = (fx_e / fx_s) - 1.0 if fx_s > 0 else 0.0
                    years = max(1.0 / 365.25, cal_days / 365.25)
                    cagr_usd = ((1.0 + max(-0.99, ret_usd)) ** (1.0 / years)) - 1.0
                    m = {
                        "return_pen": 0.0,
                        "return_usd": ret_usd,
                        "fx_contrib_pen": -ret_usd,
                        "cagr_usd": cagr_usd,
                        "max_drawdown": 0.0,
                        "sortino": 0.0,
                        "calmar": 0.0,
                        "total_cost_pct": 0.0,
                    }
                    win_metrics.append(m)
                    if w_idx in bench_ret_pen_by_win:
                        win_vs_bench.append(m["return_pen"] > bench_ret_pen_by_win[w_idx])
                    continue

                if spec.dynamic_rule:
                    w_map, w_comp = dyn_cache[(spec.dynamic_rule, spec.universe_scope, w_idx)]
                    if not w_map:
                        continue
                    last_weights = w_map
                    all_windows_compliant = all_windows_compliant and w_comp
                else:
                    w_map = spec.weights

                cols = [ticker_to_col[t] for t in w_map if t in ticker_to_col]
                if len(cols) != len(w_map):
                    continue
                sub_px = px_arr[s_idx : e_idx + 1, :][:, cols]
                if np.isnan(sub_px).any():
                    continue

                w_vec = np.array([w_map[clean_prices.columns[c]] for c in cols], dtype=float)
                reb_idxs = reb_cache.get((w_idx, spec.rebalance_days), []) if spec.rebalance_days > 0 else ()
                m = _simulate_window_with_costs(
                    px_arr[s_idx : e_idx + 1, :],
                    cols,
                    w_vec,
                    capital_pen=capital_pen,
                    fx_window=fx_arr[s_idx : e_idx + 1],
                    rebalance_indices=reb_idxs,
                    actual_cal_days=cal_days,
                    fx_spread_pct=fx_spread_pct,
                    fee_pct=fee_pct,
                    min_fee_usd=min_fee_usd,
                    slippage_pct=slippage_pct,
                    whole_shares=whole_shares,
                )
                win_metrics.append(m)
                if w_idx in bench_ret_pen_by_win:
                    win_vs_bench.append(m["return_pen"] > bench_ret_pen_by_win[w_idx])

            if not win_metrics:
                continue

            total_evaluations += len(win_metrics)
            rets_pen = [m["return_pen"] for m in win_metrics]
            rets_usd = [m["return_usd"] for m in win_metrics]
            fx_contribs = [m["fx_contrib_pen"] for m in win_metrics]
            cagrs = [m["cagr_usd"] for m in win_metrics]
            calmars = [m["calmar"] for m in win_metrics]
            sortinos = [m["sortino"] for m in win_metrics]
            mdds = [m["max_drawdown"] for m in win_metrics]
            costs = [m["total_cost_pct"] for m in win_metrics]

            p90_mdd = float(np.percentile(mdds, 10))
            win_bench = (sum(1 for x in win_vs_bench if x) / len(win_vs_bench)) if win_vs_bench else 0.0
            win_cash = sum(1 for x in rets_pen if x > 0.0) / len(rets_pen)

            horizon_raw.append(
                {
                    "portfolio_id": spec.portfolio_id,
                    "family": spec.family,
                    "horizon_days": h_days,
                    "policy_compliant": bool(all_windows_compliant),
                    "n_etfs": len(last_weights),
                    "rebalance_days": int(spec.rebalance_days),
                    "weights": last_weights,
                    "n_windows": len(win_metrics),
                    "median_return_pen": round(float(np.median(rets_pen)), 6),
                    "median_return_usd": round(float(np.median(rets_usd)), 6),
                    "median_fx_contrib_pen": round(float(np.median(fx_contribs)), 6),
                    "median_cagr_usd": round(float(np.median(cagrs)), 6),
                    "median_calmar": round(float(np.median(calmars)), 4),
                    "median_sortino": round(float(np.median(sortinos)), 4),
                    "p90_max_drawdown": round(p90_mdd, 6),
                    "win_rate_vs_benchmark": round(float(win_bench), 4),
                    "win_rate_vs_pen_cash": round(float(win_cash), 4),
                    "median_total_cost_pct": round(float(np.median(costs)), 6),
                }
            )

        if not horizon_raw:
            continue

        r_ret = _dense_rank_values([(r["portfolio_id"], r["median_return_pen"]) for r in horizon_raw], reverse=True)
        r_cal = _dense_rank_values([(r["portfolio_id"], r["median_calmar"]) for r in horizon_raw], reverse=True)
        r_sor = _dense_rank_values([(r["portfolio_id"], r["median_sortino"]) for r in horizon_raw], reverse=True)
        r_mdd = _dense_rank_values([(r["portfolio_id"], abs(r["p90_max_drawdown"])) for r in horizon_raw], reverse=False)
        r_wb = _dense_rank_values([(r["portfolio_id"], r["win_rate_vs_benchmark"]) for r in horizon_raw], reverse=True)
        r_wc = _dense_rank_values([(r["portfolio_id"], r["win_rate_vs_pen_cash"]) for r in horizon_raw], reverse=True)

        for row in horizon_raw:
            pid = row["portfolio_id"]
            row["composite_score"] = round(
                (r_ret[pid] + r_cal[pid] + r_sor[pid] + r_mdd[pid] + r_wb[pid] + r_wc[pid]) / 6.0,
                4,
            )

        horizon_raw.sort(
            key=lambda r: (
                r["composite_score"],
                -r["median_return_pen"],
                -r["median_calmar"],
                r["portfolio_id"],
            )
        )
        for rank_idx, row in enumerate(horizon_raw, start=1):
            all_results.append(
                BatchSweepPortfolioResult(
                    overall_rank=rank_idx,
                    **row,
                )
            )

    start_str = dates[0].strftime("%Y-%m-%d")
    end_str = dates[-1].strftime("%Y-%m-%d")
    base_horizon = max(int(h) for h in horizons)
    effective_independent_windows = max(
        1, int((dates[-1] - dates[0]).days // max(1, base_horizon))
    )
    cost_cfg = {
        "fx_spread_pct": float(fx_spread_pct),
        "fee_pct": float(fee_pct),
        "min_fee_usd": float(min_fee_usd),
        "slippage_pct": float(slippage_pct),
        "step_days": int(step_days),
        "seed": int(seed),
        "whole_shares": bool(whole_shares),
    }
    summary, summary_md = distill_sweep_summary(
        all_results,
        capital_pen=capital_pen,
        horizons=horizons,
        n_portfolios=len(specs),
        n_evaluations=total_evaluations,
        start_date=start_str,
        end_date=end_str,
        data_caveats=data_caveats or {},
        cost_config=cost_cfg,
    )
    summary["effective_independent_windows"] = effective_independent_windows
    summary_md += (
        f"\n\n> **Nota metodológica (P3):** Ventanas independientes efectivas estimadas "
        f"(horizonte {base_horizon}d): `{effective_independent_windows}`. Los rankings de "
        f"ventanas solapadas son exploratorios y los ETFs de EE. UU. del laboratorio tienen "
        f"implicancias tributarias distintas a los UCITS.\n"
    )

    sweep_id: int | None = None
    if persist:
        sweep_id = create_batch_sweep(
            journal_db,
            capital_pen=capital_pen,
            horizons=list(horizons),
            n_portfolios=len(specs),
            n_evaluations=total_evaluations,
            config=cost_cfg,
            summary=summary,
            summary_markdown=summary_md,
            results=[asdict(r) for r in all_results],
        )

    return BatchSweepReport(
        sweep_id=sweep_id,
        capital_pen=float(capital_pen),
        horizons=tuple(int(h) for h in horizons),
        n_portfolios=len(specs),
        n_evaluations=total_evaluations,
        start_date=start_str,
        end_date=end_str,
        config=cost_cfg,
        summary=summary,
        summary_markdown=summary_md,
        results=tuple(all_results),
    )


def run_batch_sweep_from_db(
    market_db: str | Path | None = None,
    *,
    as_of: str | None = None,
    policy_path: str | Path | None = None,
    rubros_path: str | Path | None = None,
    capital_pen: float = 1500.0,
    horizons: Sequence[int] = DEFAULT_HORIZONS,
    n_portfolios: int = 400,
    step_days: int = 63,
    fx_spread_pct: float | None = None,
    fee_pct: float | None = None,
    min_fee_usd: float | None = None,
    slippage_pct: float | None = None,
    seed: int = 42,
    journal_db: str | Path | None = None,
    persist: bool = True,
    whole_shares: bool = False,
) -> BatchSweepReport:
    """Lee precios y FX PEN/USD de market.db (:ro) sin truncar y ejecuta el barrido."""
    prices, fx_series, vix_series, caveats = load_untruncated_price_and_fx(
        market_db, as_of=as_of
    )
    return run_batch_sweep(
        prices,
        fx_series,
        policy_path=policy_path,
        rubros_path=rubros_path,
        vix_series=vix_series,
        data_caveats=caveats,
        capital_pen=capital_pen,
        horizons=horizons,
        n_portfolios=n_portfolios,
        step_days=step_days,
        fx_spread_pct=fx_spread_pct,
        fee_pct=fee_pct,
        min_fee_usd=min_fee_usd,
        slippage_pct=slippage_pct,
        seed=seed,
        journal_db=journal_db,
        persist=persist,
        whole_shares=whole_shares,
    )


def render_batch_sweep_table(report: BatchSweepReport, *, top_n: int = 12) -> str:
    """Renderiza el ranking agregado del barrido por horizonte."""
    lines = [
        f"Barrido S/ {report.capital_pen:.0f} | sweep_id={report.sweep_id} | "
        f"carteras={report.n_portfolios} | evaluaciones={report.n_evaluations} | "
        f"rango={report.start_date}..{report.end_date}",
    ]
    for h in report.horizons:
        rows = [r for r in report.results if r.horizon_days == h][:top_n]
        lines.append(f"\n--- Horizonte {h} días (Top {len(rows)}) ---")
        lines.append(
            f"{'#':>3} {'Cartera':<22} {'Familia':<20} {'IPS':<4} {'Reb':>4} "
            f"{'MedPEN':>8} {'MedUSD':>8} {'Calmar':>7} {'p90MDD':>8} {'Costo':>7} {'WinB':>6}"
        )
        for r in rows:
            lines.append(
                f"{r.overall_rank:>3} {r.portfolio_id:<22} {r.family:<20} "
                f"{'OK' if r.policy_compliant else 'LAB':<4} {r.rebalance_days:>3}d "
                f"{r.median_return_pen:>+8.2%} {r.median_return_usd:>+8.2%} "
                f"{r.median_calmar:>7.2f} {r.p90_max_drawdown:>8.2%} "
                f"{r.median_total_cost_pct:>7.2%} {r.win_rate_vs_benchmark:>6.1%}"
            )
    return "\n".join(lines)
