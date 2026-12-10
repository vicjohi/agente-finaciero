"""Control determinista previo a cualquier propuesta. Sin red, sin LLM, falla cerrado."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Sequence

import yaml

from src.db.schema import connect_sqlite

DEFAULT_DECISION_CONFIG_PATH = Path("config/decision.yaml")

BLOQUEADO = "BLOQUEADO"
REPONER_LIQUIDEZ = "REPONER_LIQUIDEZ"
NO_ACTUAR = "NO_ACTUAR"
PROPONER = "PROPONER"


@dataclass(frozen=True)
class DecisionInput:
    """Entradas deterministas para evaluar frescura, calidad, liquidez y reglas."""

    as_of: date
    price_dates: dict[str, date | None]
    required_tickers: tuple[str, ...]
    fx_date: date | None
    personal_date: date | None
    liquidity_months: float | None
    max_drift: float | None
    contribution: float
    estimated_cost_pct: float | None
    validator_approved: bool
    simulation_done: bool
    projected_liquidity_months: float | None = None
    data_quality_errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class DecisionResult:
    """Resultado cerrado del gate de decisión."""

    status: str
    reasons: tuple[str, ...]


def load_decision_thresholds(config_path: str | Path | None = None) -> dict[str, Any]:
    """Carga los umbrales de frescura y calidad desde config/decision.yaml."""
    path = Path(config_path or DEFAULT_DECISION_CONFIG_PATH)
    if not path.is_file():
        raise FileNotFoundError(f"No existe archivo de umbrales en '{path}'.")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict) or "max_antiguedad_dias" not in data:
        raise ValueError(f"Estructura inválida en '{path}': falta 'max_antiguedad_dias'.")
    return data


def _valid(x: Any) -> bool:
    return (
        not isinstance(x, bool)
        and isinstance(x, (int, float))
        and math.isfinite(x)
        and x >= 0
    )


def _stale(label: str, when: date | None, as_of: date, max_days: int) -> str | None:
    if when is None:
        return f"{label}: sin fecha"
    age = (as_of - when).days
    if age < 0:
        return f"{label}: fecha posterior al corte (look-ahead)"
    if age > max_days:
        return f"{label}: {age} días de antigüedad (máximo {max_days})"
    return None


def _parse_iso_date(raw: Any) -> date | None:
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return raw.date()
    if isinstance(raw, date):
        return raw
    txt = str(raw).strip()[:10]
    if not txt:
        return None
    return date.fromisoformat(txt)


def validate_market_data_quality(
    market_db_path: str | Path,
    tickers: Sequence[str],
    *,
    base_currency: str = "USD",
    fx_currencies: set[str] | None = None,
    thresholds: dict[str, Any] | None = None,
    as_of: date | None = None,
) -> dict[str, Any]:
    """Verifica reglas 3–5 de data-quality-gate en market.db (:ro)."""
    path = Path(market_db_path)
    norm_tickers = [str(t).strip().upper() for t in tickers if str(t).strip()]
    base_ccy = str(base_currency or "USD").strip().upper()
    cfg = thresholds or {}
    quality_cfg = cfg.get("calidad_datos") or {}
    max_jump = float(quality_cfg.get("max_salto_diario_pct", 0.35))
    min_obs = int(quality_cfg.get("min_observaciones_metrica", 2))
    jump_window_days = int(quality_cfg.get("ventana_salto_dias", 120))
    raw_exceptions = quality_cfg.get("excepciones_salto") or []
    jump_exceptions: set[tuple[str, str]] = set()
    for item in raw_exceptions:
        if isinstance(item, dict):
            key_name = str(item.get("ticker") or item.get("pair") or "").strip().upper()
            exc_dt = str(item.get("date") or "").strip()[:10]
            if key_name and exc_dt:
                jump_exceptions.add((key_name, exc_dt))

    price_dates: dict[str, date | None] = {t: None for t in norm_tickers}
    errors: list[str] = []

    if not path.is_file():
        return {
            "price_dates": price_dates,
            "fx_date": None,
            "errors": (f"market.db no existe en '{path}'",),
        }

    cutoff_iso = as_of.isoformat() if as_of is not None else None
    seen_currencies: set[str] = set()

    with connect_sqlite(path, read_only=True) as conn:
        for ticker in norm_tickers:
            params: list[Any] = [ticker]
            date_filter = ""
            if cutoff_iso is not None:
                date_filter = "AND date <= ?"
                params.append(cutoff_iso)

            rows = conn.execute(
                f"""
                SELECT date, close, adj_close, currency
                FROM prices_daily
                WHERE ticker = ? {date_filter}
                ORDER BY date ASC
                """,
                params,
            ).fetchall()

            if not rows:
                errors.append(f"precio {ticker}: sin registros disponibles")
                continue

            valid_series: list[tuple[date | None, float]] = []
            latest_dt: date | None = None
            for row in rows:
                row_dt = _parse_iso_date(row["date"])
                if row_dt is not None and (latest_dt is None or row_dt > latest_dt):
                    latest_dt = row_dt

                px_raw = row["adj_close"] if row["adj_close"] is not None else row["close"]
                if px_raw is None or isinstance(px_raw, bool):
                    errors.append(f"precio {ticker}: valor nulo o inválido en {row['date']}")
                    continue
                px = float(px_raw)
                if not math.isfinite(px) or px <= 0:
                    errors.append(f"precio {ticker}: valor <= 0 o no finito en {row['date']}")
                    continue

                ccy = str(row["currency"] or "").strip().upper()
                if not ccy:
                    errors.append(f"precio {ticker}: moneda desconocida en {row['date']}")
                else:
                    seen_currencies.add(ccy)
                valid_series.append((row_dt, px))

            ref_dt = as_of or latest_dt
            window_start = (
                (ref_dt - timedelta(days=jump_window_days))
                if (ref_dt is not None and jump_window_days > 0)
                else None
            )
            for idx in range(1, len(valid_series)):
                prev_px = valid_series[idx - 1][1]
                cur_dt, cur_px = valid_series[idx]
                daily_ret = abs((cur_px / prev_px) - 1.0)
                if daily_ret > max_jump:
                    in_window = window_start is None or cur_dt is None or cur_dt >= window_start
                    cur_iso = cur_dt.isoformat() if cur_dt is not None else ""
                    if in_window and (ticker, cur_iso) not in jump_exceptions:
                        errors.append(
                            f"precio {ticker}: salto diario anómalo ({daily_ret:.1%}) en {cur_iso}"
                        )

            price_dates[ticker] = latest_dt
            if len(valid_series) < min_obs:
                errors.append(
                    f"precio {ticker}: historia insuficiente ({len(valid_series)} < {min_obs})"
                )

        # Regla 4: verificar disponibilidad, frescura y salto diario de FX por par requerido.
        fx_params: list[Any] = []
        fx_filter = "WHERE date <= ?" if cutoff_iso is not None else ""
        if cutoff_iso is not None:
            fx_params.append(cutoff_iso)

        fx_series_rows = conn.execute(
            f"""
            SELECT base_currency, quote_currency, date, rate
            FROM fx_rates
            {fx_filter}
            ORDER BY base_currency ASC, quote_currency ASC, date ASC
            """,
            fx_params,
        ).fetchall()

    pair_max_dates: dict[tuple[str, str], date] = {}
    pair_rates: dict[tuple[str, str], list[tuple[date, float]]] = {}
    for row in fx_series_rows:
        b = str(row["base_currency"] or "").strip().upper()
        q = str(row["quote_currency"] or "").strip().upper()
        dt = _parse_iso_date(row["date"])
        rate_val = float(row["rate"]) if row["rate"] is not None else 0.0
        if dt is None or not math.isfinite(rate_val) or rate_val <= 0:
            continue
        pair = (b, q)
        pair_rates.setdefault(pair, []).append((dt, rate_val))
        prev_max = pair_max_dates.get(pair)
        if prev_max is None or dt > prev_max:
            pair_max_dates[pair] = dt

    ref_currencies = {str(c).strip().upper() for c in (fx_currencies or set()) if str(c).strip()}
    foreign_currencies = {c for c in seen_currencies if c != base_ccy}
    required_pair_dates: list[date] = []

    for ccy in sorted(foreign_currencies):
        candidate_pairs = [p for p in ((ccy, base_ccy), (base_ccy, ccy)) if p in pair_max_dates]
        if candidate_pairs:
            best_pair = max(candidate_pairs, key=lambda p: pair_max_dates[p])
            pair_label = f"{best_pair[0]}/{best_pair[1]}"
            required_pair_dates.append(pair_max_dates[best_pair])
            series = pair_rates.get(best_pair, [])
            fx_ref_dt = as_of or pair_max_dates[best_pair]
            fx_win_start = (
                (fx_ref_dt - timedelta(days=jump_window_days))
                if (fx_ref_dt is not None and jump_window_days > 0)
                else None
            )
            for idx in range(1, len(series)):
                prev_r = series[idx - 1][1]
                cur_dt, cur_r = series[idx]
                fx_jump = abs((cur_r / prev_r) - 1.0)
                if fx_jump > max_jump:
                    in_window = fx_win_start is None or cur_dt >= fx_win_start
                    if in_window and (pair_label, cur_dt.isoformat()) not in jump_exceptions:
                        errors.append(
                            f"tipo de cambio {pair_label}: salto diario anómalo ({fx_jump:.1%}) en {cur_dt.isoformat()}"
                        )
        elif ccy not in ref_currencies:
            errors.append(f"tipo de cambio {ccy}/{base_ccy}: no disponible")

    fx_date: date | None = min(required_pair_dates) if required_pair_dates else None

    # Si todas las monedas coinciden con moneda_base y no hay FX extranjero requerido, usar latest price date como fx_date.
    if not foreign_currencies and fx_date is None:
        valid_dates = [d for d in price_dates.values() if d is not None]
        fx_date = max(valid_dates) if valid_dates else None

    return {
        "price_dates": price_dates,
        "fx_date": fx_date,
        "errors": tuple(dict.fromkeys(errors)),
    }


def evaluate(
    data: DecisionInput,
    policy: dict[str, Any],
    thresholds: dict[str, Any],
) -> DecisionResult:
    """Evalúa frescura, calidad, liquidez (Opción A), bandas, validador y simulación."""
    limits = thresholds["max_antiguedad_dias"]
    problems: list[str | None] = [
        _stale(f"precio {t}", data.price_dates.get(t), data.as_of, int(limits["precios"]))
        for t in data.required_tickers
    ]
    problems.append(_stale("tipo de cambio", data.fx_date, data.as_of, int(limits["fx"])))
    problems.append(_stale("datos personales", data.personal_date, data.as_of, int(limits["personal"])))
    if not data.required_tickers:
        problems.append("no hay tickers que evaluar")

    numeric_checks: list[tuple[str, Any]] = [
        ("liquidity_months", data.liquidity_months),
        ("max_drift", data.max_drift),
        ("contribution", data.contribution),
        ("estimated_cost_pct", data.estimated_cost_pct),
    ]
    if data.projected_liquidity_months is not None:
        numeric_checks.append(("projected_liquidity_months", data.projected_liquidity_months))

    for name, val in numeric_checks:
        if not _valid(val):
            problems.append(f"{name}: ausente o inválido")

    for err in data.data_quality_errors:
        if str(err).strip():
            problems.append(str(err).strip())

    clean_problems = tuple(dict.fromkeys(p for p in problems if p))
    if clean_problems:
        return DecisionResult(BLOQUEADO, clean_problems)

    # Opción A: si hay projected_liquidity_months (tras reservar déficit con el aporte),
    # se exige alcanzar liquidez_meses_gasto antes de proponer compras de riesgo.
    effective_liquidity = (
        float(data.projected_liquidity_months)
        if data.projected_liquidity_months is not None
        else float(data.liquidity_months)
    )
    if effective_liquidity < float(policy["liquidez_meses_gasto"]):
        return DecisionResult(REPONER_LIQUIDEZ, ("liquidez bajo el mínimo de la política",))

    if float(data.contribution) == 0.0 and float(data.max_drift) <= float(policy["banda_rebalanceo"]):
        return DecisionResult(NO_ACTUAR, ("dentro de banda y sin aporte nuevo",))

    if float(data.contribution) > 0.0 and float(data.max_drift) <= float(policy["banda_rebalanceo"]):
        min_pen = float(policy.get("aporte_minimo_pen") or 0.0)
        if str(policy.get("moneda_base", "")).strip().upper() == "PEN" and min_pen > 0 and float(data.contribution) < min_pen:
            return DecisionResult(
                NO_ACTUAR,
                (
                    f"aporte ({data.contribution:.2f} PEN) bajo aporte_minimo_pen ({min_pen:.0f} PEN): acumular antes de operar",
                ),
            )
        if float(data.estimated_cost_pct) > float(policy["costo_operacion_max_pct"]):
            return DecisionResult(
                NO_ACTUAR,
                ("costo estimado con mínimo supera el tope: acumular mayor monto o concentrar en 1 ETF",),
            )

    failures: list[str] = []
    if data.validator_approved is not True:
        failures.append("validator.py no aprobó")
    if data.simulation_done is not True:
        failures.append("falta la simulación pre-orden")
    if float(data.estimated_cost_pct) > float(policy["costo_operacion_max_pct"]):
        failures.append("costo estimado sobre el máximo")
    if failures:
        return DecisionResult(BLOQUEADO, tuple(failures))

    return DecisionResult(PROPONER, ("requiere confirmación humana",))


def canonical_orders_for_hash(
    orders: Sequence[Any],
    prices_by_ticker: dict[str, float] | None = None,
    *,
    allow_fractional: bool | dict[str, bool] = True,
) -> list[dict[str, Any]]:
    """Convierte órdenes de rebalanceo en lista canónica determinista para hashing."""
    canonical: list[dict[str, Any]] = []
    px_map = {str(k).upper(): float(v) for k, v in (prices_by_ticker or {}).items()}
    for order in orders:
        if isinstance(order, dict):
            ticker = str(order.get("ticker", "")).strip().upper()
            action = str(order.get("action") or order.get("side") or "").strip().upper()
            amount_base = round(float(order.get("amount_base", 0.0)), 4)
            qty = order.get("quantity")
            is_frac = (
                bool(allow_fractional.get(ticker, True))
                if isinstance(allow_fractional, dict)
                else bool(allow_fractional)
            )
            if qty is None:
                px = px_map.get(ticker, 0.0)
                if px > 0:
                    qty = round(amount_base / px, 4) if is_frac else float(math.floor(amount_base / px))
                else:
                    qty = 0.0
            else:
                qty = round(float(qty), 4) if is_frac else float(math.floor(float(qty)))
        else:
            ticker = str(getattr(order, "ticker", "")).strip().upper()
            action = str(getattr(order, "action", "")).strip().upper()
            amount_base = round(float(getattr(order, "amount_base", 0.0)), 4)
            is_frac = (
                bool(allow_fractional.get(ticker, True))
                if isinstance(allow_fractional, dict)
                else bool(allow_fractional)
            )
            px = px_map.get(ticker, 0.0)
            if px > 0:
                qty = round(amount_base / px, 4) if is_frac else float(math.floor(amount_base / px))
            else:
                qty = 0.0
        canonical.append(
            {
                "ticker": ticker,
                "action": action,
                "amount_base": amount_base,
                "quantity": qty,
            }
        )
    return canonical


def proposal_hash(orders: list[dict[str, Any]]) -> str:
    """Identifica exactamente las órdenes que la persona revisó."""
    canonical = sorted(json.dumps(o, sort_keys=True, allow_nan=False) for o in orders)
    return hashlib.sha256("\n".join(canonical).encode("utf-8")).hexdigest()


def can_execute(
    result: DecisionResult,
    orders: list[dict[str, Any]],
    confirmed_hash: str | None,
) -> bool:
    """Devuelve True solo si hay órdenes, el gate está en PROPONER y el hash coincide."""
    return bool(orders) and result.status == PROPONER and confirmed_hash == proposal_hash(orders)
