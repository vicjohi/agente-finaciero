"""Capa multi-proveedor (yfinance, stooq, BCRP) con normalización de escala y validación cruzada."""

from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import time
import urllib.parse
import urllib.request
from datetime import date, datetime, time as dtime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

import pandas as pd
import yaml

from src.engine.fx import today_lima
from src.jobs.sync_market import (
    DEFAULT_MAX_RETRIES,
    _configure_yfinance_cache,
    _fetch_history_with_retries,
)

DEFAULT_MERCADOS_PATH = Path("config/mercados.yaml")
DEFAULT_HTTP_TIMEOUT = 20

_SPANISH_MONTHS: dict[str, int] = {
    "ene": 1,
    "feb": 2,
    "mar": 3,
    "abr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "ago": 8,
    "set": 9,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dic": 12,
}

_BCRP_DATE_RE = re.compile(r"^(\d{1,2})[./-]([A-Za-z]{3})[./-](\d{2,4})$")
_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})")


def load_markets_config(path: str | Path | None = None) -> dict[str, Any]:
    """Carga la configuración de proveedores y escalas desde config/mercados.yaml."""
    resolved = Path(path or DEFAULT_MERCADOS_PATH)
    if not resolved.is_file():
        raise FileNotFoundError(f"No existe configuración multi-fuente en '{resolved}'.")
    data = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Formato YAML inválido en '{resolved}'.")
    return data


def _default_http_get(url: str, timeout: int = DEFAULT_HTTP_TIMEOUT) -> str:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "fin-agent/1.0 (+local-market-sync)",
            "Accept": "application/json,text/csv,*/*",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    return raw.decode("utf-8", errors="replace")


def normalize_currency_and_scale(
    rows: list[dict[str, Any]],
    *,
    expected_currency: str = "USD",
    reported_currency: str | None = None,
    scale: float = 1.0,
) -> list[dict[str, Any]]:
    """Normaliza cotizaciones (incluyendo pence GBp/GBX -> GBP) y escala configurada."""
    if not rows:
        return []
    if scale <= 0:
        raise ValueError(f"scale debe ser positivo, se recibió {scale}")

    raw_rep = str(reported_currency).strip() if reported_currency else ""
    is_pence = raw_rep in {"GBp", "GBX"}
    factor = float(scale) * (0.01 if is_pence else 1.0)

    out_currency = "GBP" if is_pence else (raw_rep.upper() or str(expected_currency).upper())
    normalized: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        for col in ("open", "high", "low", "close", "adj_close"):
            if col in item and item[col] is not None:
                val = float(item[col])
                item[col] = val * factor
        item["currency"] = out_currency
        normalized.append(item)
    return normalized


def parse_stooq_csv(
    csv_text: str,
    *,
    ticker: str,
    currency: str = "USD",
    scale: float = 1.0,
    source: str = "stooq",
) -> list[dict[str, Any]]:
    """Parsea una respuesta CSV diaria de Stooq para precios de ETF."""
    text = (csv_text or "").strip()
    if not text or "no data" in text.lower():
        return []

    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        return []

    rows: list[dict[str, Any]] = []
    norm_ticker = str(ticker).strip().upper()
    norm_ccy = str(currency).strip().upper() or "USD"

    for rec in reader:
        raw_date = str(rec.get("Date") or rec.get("date") or "").strip()
        m_iso = _ISO_DATE_RE.match(raw_date)
        if not m_iso:
            continue
        date_str = f"{m_iso.group(1)}-{m_iso.group(2)}-{m_iso.group(3)}"

        raw_close = str(rec.get("Close") or rec.get("close") or "").strip()
        try:
            close_val = float(raw_close)
        except ValueError:
            continue
        if not math.isfinite(close_val) or close_val <= 0:
            continue

        def _opt_float(key: str, fallback: float) -> float:
            raw_v = str(rec.get(key) or rec.get(key.lower()) or "").strip()
            if not raw_v:
                return fallback
            try:
                parsed = float(raw_v)
                return parsed if math.isfinite(parsed) else fallback
            except ValueError:
                return fallback

        rows.append(
            {
                "ticker": norm_ticker,
                "date": date_str,
                "open": _opt_float("Open", close_val),
                "high": _opt_float("High", close_val),
                "low": _opt_float("Low", close_val),
                "close": close_val,
                "adj_close": close_val,
                "volume": _opt_float("Volume", 0.0),
                "currency": norm_ccy,
                "source": source,
            }
        )

    return normalize_currency_and_scale(
        rows,
        expected_currency=norm_ccy,
        reported_currency=norm_ccy,
        scale=scale,
    )


def parse_stooq_fx_csv(
    csv_text: str,
    *,
    base_currency: str,
    quote_currency: str,
    invert: bool = False,
    source: str = "stooq",
) -> list[dict[str, Any]]:
    """Parsea CSV diario de Stooq para un par cambiario y lo normaliza a base->quote."""
    text = (csv_text or "").strip()
    if not text or "no data" in text.lower():
        return []

    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        return []

    base_u = str(base_currency).strip().upper()
    quote_u = str(quote_currency).strip().upper()
    rows: list[dict[str, Any]] = []

    for rec in reader:
        raw_date = str(rec.get("Date") or rec.get("date") or "").strip()
        m_iso = _ISO_DATE_RE.match(raw_date)
        if not m_iso:
            continue
        date_str = f"{m_iso.group(1)}-{m_iso.group(2)}-{m_iso.group(3)}"

        raw_close = str(rec.get("Close") or rec.get("close") or "").strip()
        try:
            rate = float(raw_close)
        except ValueError:
            continue
        if not math.isfinite(rate) or rate <= 0:
            continue
        if invert:
            rate = 1.0 / rate

        rows.append(
            {
                "base_currency": base_u,
                "quote_currency": quote_u,
                "date": date_str,
                "rate": rate,
                "source": source,
            }
        )
    return rows


def _parse_bcrp_period_date(raw_name: str) -> str | None:
    text = (raw_name or "").strip()
    m_iso = _ISO_DATE_RE.match(text)
    if m_iso:
        return f"{m_iso.group(1)}-{m_iso.group(2)}-{m_iso.group(3)}"

    m_es = _BCRP_DATE_RE.match(text)
    if not m_es:
        return None
    day = int(m_es.group(1))
    month = _SPANISH_MONTHS.get(m_es.group(2).lower())
    year_raw = int(m_es.group(3))
    if month is None:
        return None
    year = (2000 + year_raw) if year_raw < 100 else year_raw
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def parse_bcrp_json(
    payload: dict[str, Any] | str,
    *,
    base_currency: str = "PEN",
    quote_currency: str = "USD",
    invert: bool = True,
    source: str = "bcrp",
) -> list[dict[str, Any]]:
    """Parsea respuesta JSON de BCRP Estadísticas convirtiendo n.d. e invirtiendo si aplica."""
    data = json.loads(payload) if isinstance(payload, str) else payload
    if not isinstance(data, dict):
        return []

    periods = data.get("periods") or []
    base_u = str(base_currency).strip().upper()
    quote_u = str(quote_currency).strip().upper()
    rows: list[dict[str, Any]] = []

    for period in periods:
        if not isinstance(period, dict):
            continue
        obs_date = _parse_bcrp_period_date(str(period.get("name", "")))
        if not obs_date:
            continue
        values = period.get("values") or []
        if not values:
            continue
        raw_val = str(values[0]).strip().replace(",", "")
        if not raw_val or raw_val.lower() in {"n.d.", "nd", "na", "null"}:
            continue
        try:
            rate = float(raw_val)
        except ValueError:
            continue
        if not math.isfinite(rate) or rate <= 0:
            continue
        if invert:
            rate = 1.0 / rate
        rows.append(
            {
                "base_currency": base_u,
                "quote_currency": quote_u,
                "date": obs_date,
                "rate": rate,
                "source": source,
            }
        )

    return rows


def _period_to_start_end(period: str, *, end_date: date | None = None) -> tuple[str, str]:
    end_d = end_date or today_lima()
    norm = str(period or "1mo").strip().lower()
    days_map = {
        "5d": 10,
        "1mo": 35,
        "3mo": 95,
        "6mo": 190,
        "1y": 370,
        "2y": 740,
        "5y": 1830,
        "max": 3650,
    }
    lookback = days_map.get(norm, 35)
    start_d = end_d - timedelta(days=lookback)
    return start_d.isoformat(), end_d.isoformat()


_EXCHANGE_CLOSE_HOURS: dict[str, tuple[str, dtime]] = {
    "LSE": ("Europe/London", dtime(16, 35)),
    "LSEETF": ("Europe/London", dtime(16, 35)),
    "NYSE": ("America/New_York", dtime(16, 10)),
    "NASDAQ": ("America/New_York", dtime(16, 10)),
    "US": ("America/New_York", dtime(16, 10)),
}


def filter_open_market_intraday_rows(
    rows: list[dict[str, Any]],
    *,
    exchange: str = "NYSE",
    now_utc: datetime | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    """Descarta la barra del día en curso si la bolsa aún no cerró (evita precios intradía)."""
    if not rows:
        return rows, False
    exch_u = str(exchange or "NYSE").strip().upper()
    tz_name, close_t = _EXCHANGE_CLOSE_HOURS.get(exch_u, ("America/New_York", dtime(16, 10)))
    utc_ref = now_utc or datetime.now(timezone.utc)
    if utc_ref.tzinfo is None:
        utc_ref = utc_ref.replace(tzinfo=timezone.utc)
    local_now = utc_ref.astimezone(ZoneInfo(tz_name))
    if local_now.weekday() >= 5 or local_now.time() >= close_t:
        return rows, False
    today_str = local_now.date().isoformat()
    filtered = [r for r in rows if str(r.get("date", ""))[:10] != today_str]
    return filtered, len(filtered) < len(rows)


def parse_twelvedata_json(
    payload: dict[str, Any] | str,
    *,
    ticker: str,
    currency: str = "USD",
    scale: float = 1.0,
    source: str = "twelvedata",
) -> list[dict[str, Any]]:
    """Parsea la respuesta JSON /time_series de Twelve Data para precios diarios."""
    data = json.loads(payload) if isinstance(payload, str) else payload
    if not isinstance(data, dict) or data.get("status") == "error":
        return []
    values = data.get("values") or []
    if not isinstance(values, list):
        return []

    rows: list[dict[str, Any]] = []
    norm_ticker = str(ticker).strip().upper()
    norm_ccy = str(currency).strip().upper() or "USD"
    for rec in values:
        if not isinstance(rec, dict):
            continue
        date_str = str(rec.get("datetime") or "").strip()[:10]
        if not _ISO_DATE_RE.match(date_str):
            continue
        try:
            close_val = float(rec.get("close", 0.0))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(close_val) or close_val <= 0:
            continue

        def _f(key: str, default: float) -> float:
            try:
                v = float(rec.get(key, default))
                return v if math.isfinite(v) else default
            except (TypeError, ValueError):
                return default

        rows.append(
            {
                "ticker": norm_ticker,
                "date": date_str,
                "open": _f("open", close_val),
                "high": _f("high", close_val),
                "low": _f("low", close_val),
                "close": close_val,
                "adj_close": close_val,
                "volume": _f("volume", 0.0),
                "currency": norm_ccy,
                "source": source,
            }
        )
    rows.sort(key=lambda r: r["date"])
    return normalize_currency_and_scale(
        rows,
        expected_currency=norm_ccy,
        reported_currency=norm_ccy,
        scale=scale,
    )


DEFAULT_TWELVEDATA_MIN_INTERVAL = 8.0
_LAST_TWELVEDATA_CALL_TS: float | None = None


def throttle_twelvedata(
    min_interval: float | None = None,
    *,
    now_fn: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> float:
    """Espacia llamadas reales a Twelve Data para respetar el límite gratuito (8 req/min)."""
    global _LAST_TWELVEDATA_CALL_TS
    if min_interval is None:
        raw_env = os.getenv("TWELVEDATA_MIN_INTERVAL_SECONDS", "").strip()
        try:
            interval = float(raw_env) if raw_env else DEFAULT_TWELVEDATA_MIN_INTERVAL
        except ValueError:
            interval = DEFAULT_TWELVEDATA_MIN_INTERVAL
    else:
        interval = float(min_interval)

    slept = 0.0
    now = float(now_fn())
    if interval > 0 and _LAST_TWELVEDATA_CALL_TS is not None:
        elapsed = now - _LAST_TWELVEDATA_CALL_TS
        if elapsed < interval:
            slept = interval - elapsed
            sleep_fn(slept)
            now = float(now_fn())
    _LAST_TWELVEDATA_CALL_TS = now
    return slept


def fetch_twelvedata_prices(
    symbol: str,
    *,
    ticker: str,
    api_key: str | None = None,
    outputsize: int = 35,
    currency: str = "USD",
    scale: float = 1.0,
    request_delay: float = 0.0,
    http_get: Callable[[str], str] | None = None,
) -> list[dict[str, Any]]:
    """Descarga precios diarios desde Twelve Data (requiere TWELVEDATA_API_KEY)."""
    key = (api_key if api_key is not None else os.getenv("TWELVEDATA_API_KEY", "")).strip()
    if not key:
        return []
    if request_delay > 0:
        time.sleep(request_delay)
    if http_get is None:
        throttle_twelvedata()
    getter = http_get or _default_http_get
    q_sym = urllib.parse.quote(symbol.strip())
    q_key = urllib.parse.quote(key)
    url = (
        f"https://api.twelvedata.com/time_series?symbol={q_sym}"
        f"&interval=1day&outputsize={int(outputsize)}&apikey={q_key}"
    )
    raw = getter(url)
    return parse_twelvedata_json(
        raw,
        ticker=ticker,
        currency=currency,
        scale=scale,
        source="twelvedata",
    )


def fetch_twelvedata_fx(
    symbol: str,
    *,
    base_currency: str,
    quote_currency: str,
    invert: bool = False,
    api_key: str | None = None,
    outputsize: int = 35,
    http_get: Callable[[str], str] | None = None,
) -> list[dict[str, Any]]:
    """Descarga tasas FX diarias desde Twelve Data."""
    key = (api_key if api_key is not None else os.getenv("TWELVEDATA_API_KEY", "")).strip()
    if not key:
        return []
    if http_get is None:
        throttle_twelvedata()
    getter = http_get or _default_http_get
    q_sym = urllib.parse.quote(symbol.strip())
    q_key = urllib.parse.quote(key)
    url = (
        f"https://api.twelvedata.com/time_series?symbol={q_sym}"
        f"&interval=1day&outputsize={int(outputsize)}&apikey={q_key}"
    )
    raw = getter(url)
    data = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(data, dict) or data.get("status") == "error":
        return []
    base_u = str(base_currency).strip().upper()
    quote_u = str(quote_currency).strip().upper()
    rows: list[dict[str, Any]] = []
    for rec in data.get("values") or []:
        if not isinstance(rec, dict):
            continue
        date_str = str(rec.get("datetime") or "").strip()[:10]
        if not _ISO_DATE_RE.match(date_str):
            continue
        try:
            rate = float(rec.get("close", 0.0))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(rate) or rate <= 0:
            continue
        if invert:
            rate = 1.0 / rate
        rows.append(
            {
                "base_currency": base_u,
                "quote_currency": quote_u,
                "date": date_str,
                "rate": rate,
                "source": "twelvedata",
            }
        )
    rows.sort(key=lambda r: r["date"])
    return rows


def parse_eodhd_json(
    payload: list[dict[str, Any]] | str,
    *,
    ticker: str,
    currency: str = "USD",
    scale: float = 1.0,
    source: str = "eodhd",
) -> list[dict[str, Any]]:
    """Parsea la respuesta JSON diaria /api/eod de EODHD."""
    data = json.loads(payload) if isinstance(payload, str) else payload
    if not isinstance(data, list):
        return []
    rows: list[dict[str, Any]] = []
    norm_ticker = str(ticker).strip().upper()
    norm_ccy = str(currency).strip().upper() or "USD"
    for rec in data:
        if not isinstance(rec, dict):
            continue
        date_str = str(rec.get("date") or "").strip()[:10]
        if not _ISO_DATE_RE.match(date_str):
            continue
        try:
            close_val = float(rec.get("close", 0.0))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(close_val) or close_val <= 0:
            continue

        def _f(key: str, default: float) -> float:
            val = rec.get(key)
            if val is None:
                return default
            try:
                parsed = float(val)
                return parsed if math.isfinite(parsed) else default
            except (TypeError, ValueError):
                return default

        adj_val = _f("adjusted_close", close_val)
        rows.append(
            {
                "ticker": norm_ticker,
                "date": date_str,
                "open": _f("open", close_val),
                "high": _f("high", close_val),
                "low": _f("low", close_val),
                "close": close_val,
                "adj_close": adj_val if adj_val > 0 else close_val,
                "volume": _f("volume", 0.0),
                "currency": norm_ccy,
                "source": source,
            }
        )
    rows.sort(key=lambda r: r["date"])
    return normalize_currency_and_scale(
        rows,
        expected_currency=norm_ccy,
        reported_currency=norm_ccy,
        scale=scale,
    )


def fetch_eodhd_prices(
    symbol: str,
    *,
    ticker: str,
    api_key: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    currency: str = "USD",
    scale: float = 1.0,
    http_get: Callable[[str], str] | None = None,
) -> list[dict[str, Any]]:
    """Descarga precios EOD desde EODHD (requiere EODHD_API_KEY)."""
    key = (api_key if api_key is not None else os.getenv("EODHD_API_KEY", "")).strip()
    if not key:
        return []
    getter = http_get or _default_http_get
    q_sym = urllib.parse.quote(symbol.strip())
    q_key = urllib.parse.quote(key)
    url = f"https://eodhd.com/api/eod/{q_sym}?api_token={q_key}&fmt=json"
    if start_date:
        url += f"&from={urllib.parse.quote(start_date[:10])}"
    if end_date:
        url += f"&to={urllib.parse.quote(end_date[:10])}"
    raw = getter(url)
    return parse_eodhd_json(
        raw,
        ticker=ticker,
        currency=currency,
        scale=scale,
        source="eodhd",
    )


def fetch_stooq_prices(
    symbol: str,
    *,
    ticker: str,
    currency: str = "USD",
    scale: float = 1.0,
    http_get: Callable[[str], str] | None = None,
) -> list[dict[str, Any]]:
    """Descarga precios diarios desde Stooq CSV para un símbolo específico."""
    getter = http_get or _default_http_get
    url = f"https://stooq.com/q/d/l/?s={symbol.strip().lower()}&i=d"
    csv_text = getter(url)
    return parse_stooq_csv(
        csv_text,
        ticker=ticker,
        currency=currency,
        scale=scale,
        source="stooq",
    )


def fetch_stooq_fx(
    symbol: str,
    *,
    base_currency: str,
    quote_currency: str,
    invert: bool = False,
    http_get: Callable[[str], str] | None = None,
) -> list[dict[str, Any]]:
    """Descarga tasas FX diarias desde Stooq CSV para un símbolo específico."""
    getter = http_get or _default_http_get
    url = f"https://stooq.com/q/d/l/?s={symbol.strip().lower()}&i=d"
    csv_text = getter(url)
    return parse_stooq_fx_csv(
        csv_text,
        base_currency=base_currency,
        quote_currency=quote_currency,
        invert=invert,
        source="stooq",
    )


def fetch_bcrp_fx(
    series_code: str,
    *,
    start_date: str,
    end_date: str,
    base_currency: str = "PEN",
    quote_currency: str = "USD",
    invert: bool = True,
    http_get: Callable[[str], str] | None = None,
) -> list[dict[str, Any]]:
    """Descarga serie cambiaria diaria desde el API JSON público del BCRP."""
    getter = http_get or _default_http_get
    url = (
        f"https://estadisticas.bcrp.gob.pe/estadisticas/series/api/"
        f"{series_code.strip()}/json/{start_date}/{end_date}"
    )
    raw = getter(url)
    return parse_bcrp_json(
        raw,
        base_currency=base_currency,
        quote_currency=quote_currency,
        invert=invert,
        source="bcrp",
    )


def fetch_yfinance_prices(
    symbol: str,
    *,
    ticker: str,
    period: str = "1mo",
    expected_currency: str = "USD",
    scale: float = 1.0,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> list[dict[str, Any]]:
    """Descarga precios desde yfinance normalizando moneda reportada (incl. GBp/GBX)."""
    import yfinance as yf

    _configure_yfinance_cache(yf)
    hist = _fetch_history_with_retries(
        yf,
        symbol,
        period,
        max_retries=max_retries,
        auto_adjust=False,
    )
    if hist is None or hist.empty:
        return []

    reported_ccy: str | None = None
    try:
        fast_info = getattr(yf.Ticker(symbol), "fast_info", None)
        if isinstance(fast_info, dict):
            reported_ccy = fast_info.get("currency")
        elif fast_info is not None:
            reported_ccy = getattr(fast_info, "currency", None)
    except Exception:
        reported_ccy = None

    rows: list[dict[str, Any]] = []
    norm_ticker = str(ticker).strip().upper()
    for idx, rec in hist.iterrows():
        close_raw = rec.get("Close")
        if pd.isna(close_raw):
            continue
        close_val = float(close_raw)
        if not math.isfinite(close_val) or close_val <= 0:
            continue
        open_raw = rec.get("Open")
        high_raw = rec.get("High")
        low_raw = rec.get("Low")
        adj_raw = rec.get("Adj Close")
        vol_raw = rec.get("Volume")
        rows.append(
            {
                "ticker": norm_ticker,
                "date": idx.strftime("%Y-%m-%d"),
                "open": close_val if pd.isna(open_raw) else float(open_raw),
                "high": close_val if pd.isna(high_raw) else float(high_raw),
                "low": close_val if pd.isna(low_raw) else float(low_raw),
                "close": close_val,
                "adj_close": close_val if pd.isna(adj_raw) else float(adj_raw),
                "volume": 0.0 if pd.isna(vol_raw) else float(vol_raw),
                "currency": str(expected_currency).upper(),
                "source": "yfinance",
            }
        )

    return normalize_currency_and_scale(
        rows,
        expected_currency=expected_currency,
        reported_currency=reported_ccy,
        scale=scale,
    )


def fetch_yfinance_fx(
    symbol: str,
    *,
    base_currency: str,
    quote_currency: str,
    period: str = "1mo",
    invert: bool = False,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> list[dict[str, Any]]:
    """Descarga tasas FX desde yfinance para un símbolo explícito."""
    import yfinance as yf

    _configure_yfinance_cache(yf)
    hist = _fetch_history_with_retries(
        yf,
        symbol,
        period,
        max_retries=max_retries,
        auto_adjust=False,
    )
    if hist is None or hist.empty:
        return []

    base_u = str(base_currency).strip().upper()
    quote_u = str(quote_currency).strip().upper()
    rows: list[dict[str, Any]] = []
    for idx, rec in hist.iterrows():
        close_raw = rec.get("Close")
        if pd.isna(close_raw):
            continue
        rate = float(close_raw)
        if not math.isfinite(rate) or rate <= 0:
            continue
        if invert:
            rate = 1.0 / rate
        rows.append(
            {
                "base_currency": base_u,
                "quote_currency": quote_u,
                "date": idx.strftime("%Y-%m-%d"),
                "rate": rate,
                "source": "yfinance",
            }
        )
    return rows


def check_cross_source_divergence(
    primary_rows: list[dict[str, Any]],
    secondary_rows: list[dict[str, Any]],
    *,
    value_key: str = "close",
    threshold_pct: float = 0.02,
) -> dict[str, Any]:
    """Compara el último cierre común (o más reciente) entre dos fuentes."""
    p_by_date = {
        str(r["date"])[:10]: r
        for r in primary_rows
        if r.get("date") and r.get(value_key) is not None
    }
    s_by_date = {
        str(r["date"])[:10]: r
        for r in secondary_rows
        if r.get("date") and r.get(value_key) is not None
    }
    if not p_by_date or not s_by_date:
        return {"divergent": False, "diff_pct": 0.0, "date": None}

    common_dates = sorted(set(p_by_date.keys()) & set(s_by_date.keys()))
    if common_dates:
        cmp_date = common_dates[-1]
        p_row = p_by_date[cmp_date]
        s_row = s_by_date[cmp_date]
    else:
        cmp_date = max(p_by_date.keys())
        p_row = p_by_date[cmp_date]
        s_row = s_by_date[max(s_by_date.keys())]

    v1 = float(p_row[value_key])
    v2 = float(s_row[value_key])
    denom = max(abs(v1), abs(v2), 1e-12)
    diff_pct = abs(v1 - v2) / denom
    return {
        "divergent": diff_pct > float(threshold_pct),
        "diff_pct": round(diff_pct, 6),
        "date": cmp_date,
        "primary_value": round(v1, 6),
        "secondary_value": round(v2, 6),
        "primary_source": p_row.get("source"),
        "secondary_source": s_row.get("source"),
    }


def fetch_with_fallback_and_validate(
    sources: list[dict[str, Any]],
    fetcher: Callable[[dict[str, Any]], list[dict[str, Any]]],
    *,
    value_key: str = "close",
    threshold_pct: float = 0.02,
    cross_validate: bool = True,
) -> dict[str, Any]:
    """Ejecuta cadena de respaldo y frena la escritura si dos fuentes difieren > threshold_pct."""
    warnings: list[str] = []
    successful: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    max_needed = 2 if cross_validate and len(sources) >= 2 else 1

    for src in sources:
        provider = str(src.get("provider", "unknown"))
        try:
            rows = fetcher(src)
        except Exception as exc:
            warnings.append(f"provider={provider} error={exc}")
            continue
        if not rows:
            warnings.append(f"provider={provider} sin datos")
            continue
        successful.append((src, rows))
        if len(successful) >= max_needed:
            break

    if not successful:
        return {
            "rows": [],
            "selected_source": None,
            "warnings": warnings,
            "skipped_divergence": False,
            "divergence_check": None,
            "contrast_status": "SIN_DATOS",
        }

    primary_src, primary_rows = successful[0]
    divergence_check: dict[str, Any] | None = None
    contrast_status = "SIN_CONTRASTE"
    if cross_validate and len(successful) >= 2:
        secondary_src, secondary_rows = successful[1]
        divergence_check = check_cross_source_divergence(
            primary_rows,
            secondary_rows,
            value_key=value_key,
            threshold_pct=threshold_pct,
        )
        if divergence_check["divergent"]:
            warnings.append(
                f"DIVERGENCIA>{threshold_pct:.1%}: {primary_src.get('provider')}="
                f"{divergence_check['primary_value']} vs {secondary_src.get('provider')}="
                f"{divergence_check['secondary_value']} en {divergence_check['date']} "
                f"(diff={divergence_check['diff_pct']:.2%}); se omite sobrescritura."
            )
            return {
                "rows": [],
                "selected_source": None,
                "warnings": warnings,
                "skipped_divergence": True,
                "divergence_check": divergence_check,
                "contrast_status": "DIVERGENTE",
            }
        contrast_status = "CONTRASTADO"
    elif cross_validate:
        warnings.append(
            f"SIN_CONTRASTE: solo respondió {primary_src.get('provider')} (no hubo 2ª fuente para comparar)."
        )

    return {
        "rows": primary_rows,
        "selected_source": str(primary_src.get("provider", "unknown")),
        "warnings": warnings,
        "skipped_divergence": False,
        "divergence_check": divergence_check,
        "contrast_status": contrast_status,
    }
