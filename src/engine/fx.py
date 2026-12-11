"""Conversión PEN <-> USD determinista que falla cerrado (sin look-ahead ni FX vencido).

Convención única del proyecto: ``usd_per_pen`` = US$ por 1 S/ (≈ 0.27), igual que
``fx_rates`` (``base_currency='PEN'``, ``quote_currency='USD'``).
"""

from __future__ import annotations

import math
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from src.db.schema import connect_sqlite


class FxUnavailableError(RuntimeError):
    """No hay tipo de cambio PEN/USD en o antes de la fecha pedida."""


class FxStaleError(RuntimeError):
    """El último tipo de cambio disponible supera la antigüedad máxima permitida."""


def today_lima(tz_name: str | None = None) -> date:
    """Devuelve la fecha calendario actual en America/Lima (o TZ configurada)."""
    import os

    resolved_tz = (tz_name or os.getenv("TZ") or "America/Lima").strip() or "America/Lima"
    return datetime.now(ZoneInfo(resolved_tz)).date()


def _to_date(raw: str | date | datetime) -> date:
    if isinstance(raw, datetime):
        return raw.date()
    if isinstance(raw, date):
        return raw
    return date.fromisoformat(str(raw).strip()[:10])


def _positive(val: object) -> bool:
    if isinstance(val, bool):
        return False
    try:
        num = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return math.isfinite(num) and num > 0


def _finite_number(val: object) -> float:
    if isinstance(val, bool):
        raise ValueError("El monto no puede ser booleano.")
    num = float(val)  # type: ignore[arg-type]
    if not math.isfinite(num):
        raise ValueError(f"Monto no finito: {val!r}")
    return num


def get_usd_per_pen(
    market_db: str | Path,
    as_of: str | date | datetime,
    *,
    max_age_days: int | None = 5,
) -> tuple[float, date]:
    """Devuelve (US$ por S/, fecha de la observación) usando solo datos <= as_of."""
    path = Path(market_db)
    if not path.is_file():
        raise FxUnavailableError(f"No existe market.db en '{path}' para consultar FX PEN/USD.")

    cutoff = _to_date(as_of)
    cutoff_iso = cutoff.isoformat()
    with connect_sqlite(path, read_only=True) as conn:
        direct = conn.execute(
            """
            SELECT date, rate FROM fx_rates
            WHERE upper(base_currency) = 'PEN' AND upper(quote_currency) = 'USD' AND date <= ?
            ORDER BY date DESC LIMIT 1
            """,
            (cutoff_iso,),
        ).fetchone()
        inverse = conn.execute(
            """
            SELECT date, rate FROM fx_rates
            WHERE upper(base_currency) = 'USD' AND upper(quote_currency) = 'PEN' AND date <= ?
            ORDER BY date DESC LIMIT 1
            """,
            (cutoff_iso,),
        ).fetchone()

    candidates: list[tuple[date, float]] = []
    if direct is not None and _positive(direct["rate"]):
        candidates.append((_to_date(str(direct["date"])), float(direct["rate"])))
    if inverse is not None and _positive(inverse["rate"]):
        candidates.append((_to_date(str(inverse["date"])), 1.0 / float(inverse["rate"])))
    if not candidates:
        raise FxUnavailableError(f"Sin tipo de cambio PEN/USD en o antes de {cutoff_iso}.")

    obs_date, rate = max(candidates, key=lambda c: c[0])
    if max_age_days is not None:
        age = (cutoff - obs_date).days
        if age > max_age_days:
            raise FxStaleError(
                f"Tipo de cambio PEN/USD de {obs_date.isoformat()} tiene {age} días (máximo {max_age_days})."
            )
    return rate, obs_date


def usd_to_pen(amount_usd: float, usd_per_pen: float) -> float:
    """Convierte un monto en USD a PEN usando usd_per_pen (US$ por 1 S/)."""
    if not _positive(usd_per_pen):
        raise ValueError("usd_per_pen debe ser finito y positivo.")
    return _finite_number(amount_usd) / float(usd_per_pen)


def pen_to_usd(amount_pen: float, usd_per_pen: float) -> float:
    """Convierte un monto en PEN a USD usando usd_per_pen (US$ por 1 S/)."""
    if not _positive(usd_per_pen):
        raise ValueError("usd_per_pen debe ser finito y positivo.")
    return _finite_number(amount_pen) * float(usd_per_pen)


def prices_in_base(
    prices_by_ticker: dict[str, float] | None,
    fx_pen_usd: float | None,
    *,
    base_currency: str = "PEN",
    ticker_currencies: dict[str, str] | None = None,
) -> dict[str, float]:
    """Convierte precios de activos (ej. USD) a moneda_base (ej. PEN = px_usd / fx_pen_usd)."""
    if not prices_by_ticker:
        return {}
    base = str(base_currency or "PEN").strip().upper()
    ccy_map = {str(k).upper(): str(v).strip().upper() for k, v in (ticker_currencies or {}).items()}
    converted: dict[str, float] = {}
    for raw_ticker, raw_px in prices_by_ticker.items():
        ticker = str(raw_ticker).strip().upper()
        if not _positive(raw_px):
            raise ValueError(f"Precio inválido para {ticker}: {raw_px!r}")
        px = float(raw_px)
        ccy = ccy_map.get(ticker, "USD")
        if ccy == base:
            converted[ticker] = px
        elif base == "PEN" and ccy == "USD":
            if not _positive(fx_pen_usd):
                raise ValueError(
                    f"Se requiere fx_pen_usd > 0 para convertir {ticker} ({ccy}) a {base}."
                )
            converted[ticker] = round(px / float(fx_pen_usd), 6)  # type: ignore[arg-type]
        elif base == "USD" and ccy == "PEN":
            if not _positive(fx_pen_usd):
                raise ValueError(
                    f"Se requiere fx_pen_usd > 0 para convertir {ticker} ({ccy}) a {base}."
                )
            converted[ticker] = round(px * float(fx_pen_usd), 6)  # type: ignore[arg-type]
        else:
            converted[ticker] = px
    return converted
