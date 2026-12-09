"""Métricas deterministas de comportamiento de masas y control de calidad exógena.

Sin red, sin LLM, sin sesgo de anticipación (point-in-time estricto ts <= as_of).
"""

from __future__ import annotations

import math
from datetime import date, datetime, timezone
from typing import Any, Iterable, Sequence

import pandas as pd

DEFAULT_CROWD_WINDOW = 20
DEFAULT_EXO_MAX_AGE_DAYS: dict[str, int] = {
    "volatilidad": 7,
    "fx": 7,
    "commodity": 10,
    "macro": 45,
    "clima": 75,
}


def parse_iso_date(raw: Any) -> date:
    """Convierte date, datetime o texto ISO8601 a date UTC sin look-ahead."""
    if isinstance(raw, datetime):
        dt = raw if raw.tzinfo is None else raw.astimezone(timezone.utc)
        return dt.date()
    if isinstance(raw, date):
        return raw
    if raw is None or isinstance(raw, bool):
        raise ValueError(f"Fecha inválida: {raw!r}")

    txt = str(raw).strip()
    if not txt:
        raise ValueError("Fecha vacía.")
    if len(txt) == 10:
        return date.fromisoformat(txt)
    dt = datetime.fromisoformat(txt.replace("Z", "+00:00"))
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc)
    return dt.date()


def is_finite_number(value: Any) -> bool:
    """Valida que el valor sea numérico real (rechaza bool, None, NaN e Inf)."""
    if value is None or isinstance(value, bool):
        return False
    try:
        num = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(num)


def filter_point_in_time(
    rows: Iterable[dict[str, Any]],
    *,
    as_of: date | datetime | str | None,
    date_key: str = "date",
) -> tuple[list[dict[str, Any]], int]:
    """Filtra estrictamente filas con fecha <= as_of y cuenta las futuras descartadas."""
    rows_list = list(rows)
    if as_of is None:
        return rows_list, 0

    cutoff = parse_iso_date(as_of)
    kept: list[dict[str, Any]] = []
    filtered = 0
    for row in rows_list:
        raw_dt = row.get(date_key)
        if raw_dt is None and date_key != "ts":
            raw_dt = row.get("ts")
        row_date = parse_iso_date(raw_dt)
        if row_date <= cutoff:
            kept.append(row)
        else:
            filtered += 1
    return kept, filtered


def _clamp_score(score: float) -> float:
    return round(max(-1.0, min(1.0, float(score))), 6)


def _prepare_clean_prices(
    prices_df: pd.DataFrame,
    *,
    ticker_to_sector: dict[str, str] | None,
    as_of: date | datetime | str | None,
) -> tuple[pd.DataFrame, int, int]:
    """Valida y normaliza precios/volumen aplicando corte estricto point-in-time."""
    if prices_df is None or prices_df.empty:
        return pd.DataFrame(columns=["ticker", "sector", "date", "px", "volume"]), 0, 0

    if "ticker" not in prices_df.columns or "date" not in prices_df.columns:
        raise ValueError("prices_df requiere columnas 'ticker' y 'date'.")
    if "close" not in prices_df.columns and "adj_close" not in prices_df.columns:
        raise ValueError("prices_df requiere columna 'close' o 'adj_close'.")

    cutoff = parse_iso_date(as_of) if as_of is not None else None
    sector_map = {str(k).strip().upper(): str(v).strip() for k, v in (ticker_to_sector or {}).items()}
    has_sector = "sector" in prices_df.columns
    has_adj = "adj_close" in prices_df.columns
    has_close = "close" in prices_df.columns
    has_vol = "volume" in prices_df.columns

    clean_records: list[dict[str, Any]] = []
    future_filtered = 0
    invalid_dropped = 0

    for rec in prices_df.to_dict(orient="records"):
        ticker = str(rec.get("ticker", "")).strip().upper()
        if not ticker:
            invalid_dropped += 1
            continue

        try:
            row_date = parse_iso_date(rec.get("date"))
        except ValueError:
            invalid_dropped += 1
            continue

        if cutoff is not None and row_date > cutoff:
            future_filtered += 1
            continue

        raw_px = rec.get("adj_close") if has_adj and rec.get("adj_close") is not None else None
        if raw_px is None or (isinstance(raw_px, float) and math.isnan(raw_px)):
            raw_px = rec.get("close") if has_close else None
        if not is_finite_number(raw_px) or float(raw_px) <= 0.0:
            invalid_dropped += 1
            continue

        raw_vol = rec.get("volume", 0.0) if has_vol else 0.0
        if raw_vol is None:
            raw_vol = 0.0
        if not is_finite_number(raw_vol) or float(raw_vol) < 0.0:
            invalid_dropped += 1
            continue

        sector_val = str(rec.get("sector") or "").strip() if has_sector else ""
        sector = sector_val or sector_map.get(ticker, "general")

        clean_records.append(
            {
                "ticker": ticker,
                "sector": sector,
                "date": row_date.isoformat(),
                "px": float(raw_px),
                "volume": float(raw_vol),
            }
        )

    if not clean_records:
        return (
            pd.DataFrame(columns=["ticker", "sector", "date", "px", "volume"]),
            future_filtered,
            invalid_dropped,
        )

    clean_df = pd.DataFrame(clean_records)
    clean_df = clean_df.sort_values(["ticker", "date"]).drop_duplicates(
        subset=["ticker", "date"], keep="last"
    )
    return clean_df.reset_index(drop=True), future_filtered, invalid_dropped


def _build_breadth_rows(
    df_ret: pd.DataFrame,
    *,
    source: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if df_ret.empty:
        return rows

    for (dt_str, sector), grp in df_ret.groupby(["date", "sector"], sort=True):
        rets = grp["ret_1d"].tolist()
        n_valid = len(rets)
        if n_valid == 0:
            continue
        n_adv = sum(1 for r in rets if r > 0.0)
        n_dec = sum(1 for r in rets if r < 0.0)
        rows.append(
            {
                "date": str(dt_str),
                "sector": str(sector),
                "ticker": "_SECTOR_",
                "metric_name": "breadth",
                "score": _clamp_score((n_adv - n_dec) / n_valid),
                "raw_value": round(n_adv / n_valid, 6),
                "sample_size": int(n_valid),
                "source": source,
            }
        )

    for dt_str, grp in df_ret.groupby("date", sort=True):
        rets = grp["ret_1d"].tolist()
        n_valid = len(rets)
        if n_valid == 0:
            continue
        n_adv = sum(1 for r in rets if r > 0.0)
        n_dec = sum(1 for r in rets if r < 0.0)
        rows.append(
            {
                "date": str(dt_str),
                "sector": "_MARKET_",
                "ticker": "_SECTOR_",
                "metric_name": "breadth",
                "score": _clamp_score((n_adv - n_dec) / n_valid),
                "raw_value": round(n_adv / n_valid, 6),
                "sample_size": int(n_valid),
                "source": source,
            }
        )
    return rows


def _build_rel_volume_rows(
    clean_df: pd.DataFrame,
    *,
    window: int,
    source: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    ticker_rows: list[dict[str, Any]] = []
    insufficient_tickers: list[str] = []

    for ticker, grp in clean_df.groupby("ticker", sort=True):
        grp = grp.sort_values("date").reset_index(drop=True)
        if len(grp) < window:
            insufficient_tickers.append(str(ticker))
            continue

        vol_ma = grp["volume"].rolling(window=window, min_periods=window).mean()
        for idx, rec in grp.iterrows():
            ma_val = vol_ma.iloc[idx]
            if not is_finite_number(ma_val) or float(ma_val) <= 0.0:
                continue
            rel_vol = float(rec["volume"]) / float(ma_val)
            score = math.tanh(math.log(max(rel_vol, 1e-9)))
            ticker_rows.append(
                {
                    "date": str(rec["date"]),
                    "sector": str(rec["sector"]),
                    "ticker": str(ticker),
                    "metric_name": "rel_volume_20d",
                    "score": _clamp_score(score),
                    "raw_value": round(rel_vol, 6),
                    "sample_size": int(window),
                    "source": source,
                }
            )

    sector_rows: list[dict[str, Any]] = []
    if ticker_rows:
        t_df = pd.DataFrame(ticker_rows)
        for (dt_str, sector), grp in t_df.groupby(["date", "sector"], sort=True):
            mean_rel_vol = float(grp["raw_value"].mean())
            sector_score = math.tanh(math.log(max(mean_rel_vol, 1e-9)))
            sector_rows.append(
                {
                    "date": str(dt_str),
                    "sector": str(sector),
                    "ticker": "_SECTOR_",
                    "metric_name": "rel_volume_20d",
                    "score": _clamp_score(sector_score),
                    "raw_value": round(mean_rel_vol, 6),
                    "sample_size": int(len(grp)),
                    "source": source,
                }
            )

    return ticker_rows + sector_rows, sorted(insufficient_tickers)


def _build_sector_zscore_rows(
    df_ret: pd.DataFrame,
    *,
    window: int,
    source: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    insufficient_sectors: list[str] = []
    if df_ret.empty:
        return rows, insufficient_sectors

    sec_daily = (
        df_ret.groupby(["sector", "date"], sort=True)
        .agg(sector_ret=("ret_1d", "mean"), n_tickers=("ret_1d", "count"))
        .reset_index()
    )

    for sector, grp in sec_daily.groupby("sector", sort=True):
        grp = grp.sort_values("date").reset_index(drop=True)
        if len(grp) < window:
            insufficient_sectors.append(str(sector))
            continue

        roll_mean = grp["sector_ret"].rolling(window=window, min_periods=window).mean()
        roll_std = grp["sector_ret"].rolling(window=window, min_periods=window).std(ddof=1)
        for idx, rec in grp.iterrows():
            mean_v = roll_mean.iloc[idx]
            std_v = roll_std.iloc[idx]
            if not is_finite_number(mean_v) or not is_finite_number(std_v) or float(std_v) <= 1e-12:
                continue
            z_val = (float(rec["sector_ret"]) - float(mean_v)) / float(std_v)
            rows.append(
                {
                    "date": str(rec["date"]),
                    "sector": str(sector),
                    "ticker": "_SECTOR_",
                    "metric_name": "sector_zscore",
                    "score": _clamp_score(math.tanh(z_val / 2.0)),
                    "raw_value": round(z_val, 6),
                    "sample_size": int(rec["n_tickers"]),
                    "source": source,
                }
            )

    return rows, sorted(insufficient_sectors)


def compute_crowd_metrics_with_report(
    prices_df: pd.DataFrame,
    *,
    ticker_to_sector: dict[str, str] | None = None,
    as_of: date | datetime | str | None = None,
    window: int = DEFAULT_CROWD_WINDOW,
    source: str = "local_prices",
) -> dict[str, Any]:
    """Calcula breadth, rel_volume_20d y sector_zscore sin look-ahead ni imputación."""
    if window < 2:
        raise ValueError(f"window debe ser >= 2, se recibió {window}")

    clean_df, future_filtered, invalid_dropped = _prepare_clean_prices(
        prices_df,
        ticker_to_sector=ticker_to_sector,
        as_of=as_of,
    )
    if clean_df.empty:
        return {
            "rows": [],
            "diagnostics": {
                "future_rows_filtered": future_filtered,
                "invalid_rows_dropped": invalid_dropped,
                "insufficient_history": {
                    "rel_volume_20d": [],
                    "sector_zscore": [],
                },
            },
        }

    clean_df["ret_1d"] = clean_df.groupby("ticker", sort=False)["px"].pct_change()
    df_ret = clean_df.dropna(subset=["ret_1d"]).copy()
    df_ret = df_ret[df_ret["ret_1d"].map(is_finite_number)]

    breadth_rows = _build_breadth_rows(df_ret, source=source)
    rel_vol_rows, insuf_rel_vol = _build_rel_volume_rows(
        clean_df, window=window, source=source
    )
    zscore_rows, insuf_zscore = _build_sector_zscore_rows(
        df_ret, window=window, source=source
    )

    all_rows = breadth_rows + rel_vol_rows + zscore_rows
    all_rows.sort(key=lambda r: (r["date"], r["sector"], r["ticker"], r["metric_name"]))

    return {
        "rows": all_rows,
        "diagnostics": {
            "future_rows_filtered": future_filtered,
            "invalid_rows_dropped": invalid_dropped,
            "insufficient_history": {
                "rel_volume_20d": insuf_rel_vol,
                "sector_zscore": insuf_zscore,
            },
        },
    }


def compute_crowd_metrics(
    prices_df: pd.DataFrame,
    *,
    ticker_to_sector: dict[str, str] | None = None,
    as_of: date | datetime | str | None = None,
    window: int = DEFAULT_CROWD_WINDOW,
    source: str = "local_prices",
) -> list[dict[str, Any]]:
    """Calcula de forma determinista métricas de masas listas para crowd_sentiment."""
    return compute_crowd_metrics_with_report(
        prices_df,
        ticker_to_sector=ticker_to_sector,
        as_of=as_of,
        window=window,
        source=source,
    )["rows"]


def validate_exogenous_data_quality(
    rows: Iterable[dict[str, Any]],
    *,
    as_of: date | datetime | str,
    max_age_days_by_domain: dict[str, int] | None = None,
    required_series: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Valida reglas de data-quality-gate sobre series exógenas sin imputar datos."""
    cutoff = parse_iso_date(as_of)
    age_limits = dict(DEFAULT_EXO_MAX_AGE_DAYS)
    if max_age_days_by_domain:
        for k, v in max_age_days_by_domain.items():
            age_limits[str(k).strip().lower()] = int(v)

    errors: list[str] = []
    series_latest: dict[str, tuple[date, str]] = {}

    for idx, row in enumerate(rows):
        sid = str(row.get("series_id", "")).strip().upper()
        domain = str(row.get("domain", "macro")).strip().lower()
        val = row.get("value")
        raw_dt = row.get("date") if row.get("date") is not None else row.get("ts")

        if not sid:
            errors.append(f"fila {idx}: series_id vacío")
            continue
        if not is_finite_number(val):
            errors.append(f"{sid}: valor no finito o ausente ({val!r})")
            continue
        try:
            obs_date = parse_iso_date(raw_dt)
        except ValueError:
            errors.append(f"{sid}: fecha inválida ({raw_dt!r})")
            continue

        if obs_date > cutoff:
            errors.append(f"{sid}: fecha {obs_date.isoformat()} posterior a corte {cutoff.isoformat()} (look-ahead)")
            continue

        prev = series_latest.get(sid)
        if prev is None or obs_date > prev[0]:
            series_latest[sid] = (obs_date, domain)

    for req in required_series or ():
        req_id = str(req).strip().upper()
        if req_id and req_id not in series_latest:
            errors.append(f"{req_id}: serie requerida ausente")

    for sid, (latest_dt, domain) in sorted(series_latest.items()):
        limit = age_limits.get(domain)
        if limit is not None:
            age = (cutoff - latest_dt).days
            if age > limit:
                errors.append(
                    f"{sid}: {age} días de antigüedad (máximo {limit} para dominio {domain})"
                )

    return {
        "status": "BLOQUEADO" if errors else "OK",
        "errors": errors,
        "series_latest": {
            sid: dt.isoformat() for sid, (dt, _) in sorted(series_latest.items())
        },
    }
