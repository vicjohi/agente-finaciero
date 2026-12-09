"""Motor determinista de mapa de calor multi-rubro y correlaciones móviles exógenas.

Sin red, sin LLM, sin sesgo de anticipación (point-in-time estricto ts <= as_of).
"""

from __future__ import annotations

import json
import math
from datetime import date, datetime, timedelta
from typing import Any, Sequence

import pandas as pd

from src.db.timescale import compute_sector_heatmap_dataframe
from src.engine.crowd_metrics import is_finite_number, parse_iso_date

DEFAULT_CORRELATION_WINDOWS: tuple[int, ...] = (30, 90)

# Especificación determinista (categoría, transformación causal) por serie exógena.
EXOGENOUS_SERIES_SPECS: dict[str, tuple[str, str]] = {
    "FEDFUNDS": ("tasas", "level"),
    "DGS10": ("tasas", "diff"),
    "DGS2": ("tasas", "diff"),
    "T10Y2Y": ("tasas", "diff"),
    "DFII10": ("tasas", "diff"),
    "BAMLH0A0HYM2": ("tasas", "diff"),
    "FX_PEN_USD": ("fx_pen_usd", "pct_change"),
    "FX_EUR_USD": ("fx_pen_usd", "pct_change"),
    "DTWEXBGS": ("fx_pen_usd", "pct_change"),
    "DCOILWTICO": ("petroleo_cobre", "pct_change"),
    "DCOILBRENTEU": ("petroleo_cobre", "pct_change"),
    "PCOPPUSDM": ("petroleo_cobre", "pct_change"),
    "COPPER": ("petroleo_cobre", "pct_change"),
    "COPPER_PROXY_COPX": ("petroleo_cobre", "pct_change"),
    "VIXCLS": ("vix", "diff"),
    "ONI_ENSO": ("clima_oni", "level"),
    "CPIAUCSL": ("macro", "level"),
    "INDPRO": ("macro", "level"),
    "PFOODINDEXM": ("commodity", "pct_change"),
}


def _clean_nullable_float(val: Any, *, decimals: int = 6) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return round(num, decimals)


def _mean_non_null(values: Sequence[Any], *, decimals: int = 6) -> float | None:
    clean = [float(v) for v in values if is_finite_number(v)]
    if not clean:
        return None
    return round(sum(clean) / len(clean), decimals)


def _extract_ticker_sector_from_catalog(
    rubros_catalog: dict[str, Any] | None,
) -> dict[str, str]:
    mapping: dict[str, str] = {}
    rubros = (rubros_catalog or {}).get("rubros") or {}
    for sector_id, meta in rubros.items():
        if not isinstance(meta, dict):
            continue
        for raw_ticker in meta.get("etfs_investigacion") or []:
            ticker = str(raw_ticker).strip().upper()
            if ticker and ticker not in mapping:
                mapping[ticker] = str(sector_id).strip()
    return mapping


def _prepare_clean_prices_for_returns(
    prices_df: pd.DataFrame,
    *,
    ticker_to_sector: dict[str, str] | None,
    cutoff: date | None,
) -> pd.DataFrame:
    if prices_df is None or prices_df.empty:
        return pd.DataFrame(columns=["ticker", "sector", "date", "px"])

    df = prices_df.copy()
    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()
    df["date"] = df["date"].map(parse_iso_date)
    if cutoff is not None:
        df = df[df["date"] <= cutoff]
    if df.empty:
        return pd.DataFrame(columns=["ticker", "sector", "date", "px"])

    if "adj_close" in df.columns:
        df["px"] = df["adj_close"].where(df["adj_close"].notna(), df.get("close"))
    else:
        df["px"] = df["close"]

    valid_mask = df["px"].map(lambda v: is_finite_number(v) and float(v) > 0.0)
    df = df[valid_mask].copy()
    if df.empty:
        return pd.DataFrame(columns=["ticker", "sector", "date", "px"])

    df["px"] = df["px"].astype(float)
    sector_map = {str(k).strip().upper(): str(v).strip() for k, v in (ticker_to_sector or {}).items()}
    if "sector" in df.columns:
        df["sector"] = df.apply(
            lambda r: str(r["sector"]).strip()
            if str(r.get("sector") or "").strip() and str(r.get("sector")).strip() != "general"
            else sector_map.get(r["ticker"], str(r.get("sector") or "general").strip() or "general"),
            axis=1,
        )
    else:
        df["sector"] = df["ticker"].map(lambda t: sector_map.get(t, "general"))

    df = df.sort_values(["ticker", "date"]).drop_duplicates(
        subset=["ticker", "date"], keep="last"
    )
    return df[["ticker", "sector", "date", "px"]].reset_index(drop=True)


def _apply_exogenous_transform(series: pd.Series, transform: str) -> pd.Series:
    if transform == "level":
        return series.astype(float)
    if transform == "diff":
        return series.astype(float).diff()
    if transform == "pct_change":
        prev = series.astype(float).shift(1)
        curr = series.astype(float)
        return (curr / prev.where(prev > 0.0)) - 1.0
    raise ValueError(f"Transformación exógena desconocida: {transform!r}")


def compute_rolling_exogenous_correlations(
    prices_df: pd.DataFrame,
    exogenous_df: pd.DataFrame | None,
    *,
    ticker_to_sector: dict[str, str] | None = None,
    as_of: date | datetime | str | None = None,
    windows: Sequence[int] = DEFAULT_CORRELATION_WINDOWS,
    include_copper_proxy: bool = True,
) -> dict[str, Any]:
    """Calcula matrices de correlación móvil (30d/90d) rubro vs variables exógenas."""
    norm_windows = tuple(int(w) for w in windows)
    if any(w < 2 for w in norm_windows):
        raise ValueError(f"Todas las ventanas de correlación deben ser >= 2: {norm_windows}")

    cutoff = parse_iso_date(as_of) if as_of is not None else None
    clean_px = _prepare_clean_prices_for_returns(
        prices_df,
        ticker_to_sector=ticker_to_sector,
        cutoff=cutoff,
    )
    matrices: dict[str, dict[str, dict[str, float | None]]] = {
        f"{w}d": {} for w in norm_windows
    }
    if clean_px.empty:
        return {
            "matrices": matrices,
            "series_meta": {},
            "insufficient_data": [],
        }

    clean_px["ret"] = clean_px.groupby("ticker", sort=False)["px"].pct_change()
    ret_df = clean_px.dropna(subset=["ret"]).copy()
    ret_df = ret_df[ret_df["ret"].map(is_finite_number)]
    if ret_df.empty:
        return {
            "matrices": matrices,
            "series_meta": {},
            "insufficient_data": [],
        }

    sec_ret_df = (
        ret_df.groupby(["sector", "date"], sort=True)["ret"]
        .mean()
        .reset_index()
        .rename(columns={"ret": "sector_ret"})
    )
    sec_ret_df["dt"] = pd.to_datetime(sec_ret_df["date"])

    exo_records: list[dict[str, Any]] = []
    if exogenous_df is not None and not exogenous_df.empty:
        dt_col = "date" if "date" in exogenous_df.columns else "ts"
        for rec in exogenous_df.to_dict(orient="records"):
            sid = str(rec.get("series_id", "")).strip().upper()
            val = rec.get("value")
            if not sid or not is_finite_number(val):
                continue
            obs_date = parse_iso_date(rec.get(dt_col))
            if cutoff is not None and obs_date > cutoff:
                continue
            exo_records.append(
                {
                    "series_id": sid,
                    "date": obs_date,
                    "domain": str(rec.get("domain", "macro")).strip().lower() or "macro",
                    "value": float(val),
                    "unit": str(rec.get("unit", "")).strip(),
                    "source": str(rec.get("source", "")).strip(),
                }
            )

    existing_ids = {r["series_id"] for r in exo_records}
    if include_copper_proxy and not ({"COPPER", "PCOPPUSDM"} & existing_ids):
        copx_px = clean_px[clean_px["ticker"] == "COPX"]
        for rec in copx_px.to_dict(orient="records"):
            exo_records.append(
                {
                    "series_id": "COPPER_PROXY_COPX",
                    "date": rec["date"],
                    "domain": "commodity",
                    "value": float(rec["px"]),
                    "unit": "USD_proxy",
                    "source": "proxy_etf_copx",
                }
            )

    if not exo_records:
        for sector in sorted(sec_ret_df["sector"].unique()):
            for w in norm_windows:
                matrices[f"{w}d"][str(sector)] = {}
        return {
            "matrices": matrices,
            "series_meta": {},
            "insufficient_data": [],
        }

    exo_clean = pd.DataFrame(exo_records)
    exo_clean = exo_clean.sort_values(["series_id", "date"]).drop_duplicates(
        subset=["series_id", "date"], keep="last"
    )
    exo_clean["dt"] = pd.to_datetime(exo_clean["date"])

    series_meta: dict[str, dict[str, str]] = {}
    for sid, grp in exo_clean.groupby("series_id", sort=True):
        domain = str(grp["domain"].iloc[-1])
        category, transform = EXOGENOUS_SERIES_SPECS.get(
            str(sid), (domain or "exogena", "diff")
        )
        series_meta[str(sid)] = {
            "category": category,
            "domain": domain,
            "transform": transform,
            "unit": str(grp["unit"].iloc[-1]),
            "source": str(grp["source"].iloc[-1]),
        }

    insufficient_data: list[dict[str, Any]] = []
    sectors = sorted(sec_ret_df["sector"].unique())
    series_ids = sorted(series_meta.keys())

    for sector in sectors:
        sec_grid = (
            sec_ret_df[sec_ret_df["sector"] == sector][["dt", "sector_ret"]]
            .sort_values("dt")
            .reset_index(drop=True)
        )
        for w in norm_windows:
            matrices[f"{w}d"][str(sector)] = {}

        for sid in series_ids:
            transform = series_meta[sid]["transform"]
            exo_grid = (
                exo_clean[exo_clean["series_id"] == sid][["dt", "value"]]
                .sort_values("dt")
                .reset_index(drop=True)
            )
            aligned = pd.merge_asof(
                sec_grid,
                exo_grid,
                on="dt",
                direction="backward",
            )
            aligned["exo_xform"] = _apply_exogenous_transform(
                aligned["value"], transform
            )
            valid_pairs = aligned[["sector_ret", "exo_xform"]].dropna()
            valid_pairs = valid_pairs[
                valid_pairs["sector_ret"].map(is_finite_number)
                & valid_pairs["exo_xform"].map(is_finite_number)
            ]

            for w in norm_windows:
                w_key = f"{w}d"
                tail = valid_pairs.tail(w)
                if len(tail) < w:
                    matrices[w_key][str(sector)][sid] = None
                    insufficient_data.append(
                        {
                            "sector": str(sector),
                            "series_id": sid,
                            "window": w_key,
                            "reason": "historia_insuficiente",
                            "observations": int(len(tail)),
                            "required": int(w),
                        }
                    )
                    continue

                std_sec = float(tail["sector_ret"].std(ddof=1))
                std_exo = float(tail["exo_xform"].std(ddof=1))
                if std_sec <= 1e-12 or std_exo <= 1e-12:
                    matrices[w_key][str(sector)][sid] = None
                    insufficient_data.append(
                        {
                            "sector": str(sector),
                            "series_id": sid,
                            "window": w_key,
                            "reason": "varianza_cero",
                            "observations": int(len(tail)),
                            "required": int(w),
                        }
                    )
                    continue

                corr_val = float(tail["sector_ret"].corr(tail["exo_xform"]))
                if not math.isfinite(corr_val):
                    matrices[w_key][str(sector)][sid] = None
                    continue
                matrices[w_key][str(sector)][sid] = round(
                    max(-1.0, min(1.0, corr_val)), 6
                )

    return {
        "matrices": matrices,
        "series_meta": series_meta,
        "insufficient_data": insufficient_data,
    }


def _resolve_effective_as_of(
    prices_df: pd.DataFrame,
    exogenous_df: pd.DataFrame | None,
    events_df: pd.DataFrame | None,
    as_of: date | datetime | str | None,
) -> date:
    if as_of is not None:
        return parse_iso_date(as_of)

    candidates: list[date] = []
    for df in (prices_df, exogenous_df, events_df):
        if df is None or df.empty:
            continue
        dt_col = "date" if "date" in df.columns else ("ts" if "ts" in df.columns else None)
        if dt_col is not None:
            candidates.extend(df[dt_col].map(parse_iso_date).tolist())
    return max(candidates) if candidates else date.today()


def _filter_df_window(
    df: pd.DataFrame | None,
    *,
    start_date: date | None,
    end_date: date,
) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=df.columns if df is not None else [])
    dt_col = "date" if "date" in df.columns else ("ts" if "ts" in df.columns else None)
    if dt_col is None:
        return df.copy()
    dates = df[dt_col].map(parse_iso_date)
    mask = dates <= end_date
    if start_date is not None:
        mask = mask & (dates >= start_date)
    return df[mask].copy().reset_index(drop=True)


def _normalize_ticker_records(ticker_df: pd.DataFrame) -> list[dict[str, Any]]:
    float_cols = {"last_close", "ret_1d", "ret_5d", "ret_20d", "ret_60d", "rel_volume_20d", "sentiment_score"}
    records: list[dict[str, Any]] = []
    for rec in ticker_df.to_dict(orient="records"):
        clean: dict[str, Any] = {}
        for k, v in rec.items():
            if k in float_cols:
                clean[k] = _clean_nullable_float(v)
            elif k == "events_30d":
                clean[k] = int(v) if v is not None and not pd.isna(v) else 0
            else:
                clean[k] = None if pd.isna(v) else v
        records.append(clean)
    return records


def _normalize_recent_events(events_df: pd.DataFrame) -> list[dict[str, Any]]:
    if events_df is None or events_df.empty:
        return []
    records: list[dict[str, Any]] = []
    for rec in events_df.to_dict(orient="records"):
        raw_dt = rec.get("date") if rec.get("date") is not None else rec.get("ts")
        sectors = rec.get("sectors")
        if sectors is None:
            sectors_list = [str(rec["sector"]).strip()] if rec.get("sector") else []
        elif isinstance(sectors, str):
            sectors_list = [s.strip() for s in json.loads(sectors) if s.strip()] if sectors.startswith("[") else [sectors]
        else:
            sectors_list = [str(s).strip() for s in sectors if str(s).strip()]

        records.append(
            {
                "event_id": str(rec.get("event_id", "")),
                "date": parse_iso_date(raw_dt).isoformat() if raw_dt is not None else "",
                "domain": str(rec.get("domain", "")).strip().lower(),
                "region": str(rec.get("region", "GLOBAL")).strip().upper(),
                "sectors": sectors_list,
                "severity": _clean_nullable_float(rec.get("severity"), decimals=4) or 0.0,
                "sentiment_score": _clean_nullable_float(rec.get("sentiment_score"), decimals=4) or 0.0,
                "summary": str(rec.get("summary", "")).strip(),
                "source": str(rec.get("source", "")).strip(),
            }
        )
    records.sort(key=lambda r: (r["date"], r["severity"], r["event_id"]), reverse=True)
    return records


def build_sector_heatmap_payload(
    prices_df: pd.DataFrame,
    *,
    exogenous_df: pd.DataFrame | None = None,
    sentiment_df: pd.DataFrame | None = None,
    events_df: pd.DataFrame | None = None,
    rubros_catalog: dict[str, Any] | None = None,
    policy_config: dict[str, Any] | None = None,
    as_of: date | datetime | str | None = None,
    sector_filter: str | None = None,
    source: str = "sqlite_ro",
    windows: Sequence[int] = DEFAULT_CORRELATION_WINDOWS,
) -> dict[str, Any]:
    """Construye el cruce completo determinista listo para CLI, JSON, MD e hipótesis."""
    effective_as_of = _resolve_effective_as_of(
        prices_df, exogenous_df, events_df, as_of
    )
    prices_cut = _filter_df_window(prices_df, start_date=None, end_date=effective_as_of)
    exo_cut = _filter_df_window(exogenous_df, start_date=None, end_date=effective_as_of)
    sent_7d = _filter_df_window(
        sentiment_df,
        start_date=effective_as_of - timedelta(days=7),
        end_date=effective_as_of,
    )
    events_30d_df = _filter_df_window(
        events_df,
        start_date=effective_as_of - timedelta(days=30),
        end_date=effective_as_of,
    )

    ticker_to_sector = _extract_ticker_sector_from_catalog(rubros_catalog)
    policy_tickers = {
        str(etf.get("ticker", "")).strip().upper()
        for etf in (policy_config or {}).get("universo_etfs", [])
        if isinstance(etf, dict) and etf.get("ticker")
    }
    policy_base_currency = str((policy_config or {}).get("moneda_base", "USD")).upper()

    ticker_df = compute_sector_heatmap_dataframe(
        prices_cut,
        sentiment_df=sent_7d,
        events_df=events_30d_df,
        ticker_to_sector=ticker_to_sector,
        as_of=effective_as_of,
    )
    ticker_records = _normalize_ticker_records(ticker_df)
    for rec in ticker_records:
        rec["en_politica"] = rec["ticker"] in policy_tickers

    corr_result = compute_rolling_exogenous_correlations(
        prices_cut,
        exo_cut,
        ticker_to_sector=ticker_to_sector,
        as_of=effective_as_of,
        windows=windows,
    )

    recent_events = _normalize_recent_events(events_30d_df)
    event_sent_by_sector: dict[str, list[float]] = {}
    event_count_by_sector: dict[str, int] = {}
    for ev in recent_events:
        for sec in ev["sectors"]:
            event_count_by_sector[sec] = event_count_by_sector.get(sec, 0) + 1
            event_sent_by_sector.setdefault(sec, []).append(ev["sentiment_score"])

    sent_by_sector: dict[str, float] = {}
    if not sent_7d.empty and "sector" in sent_7d.columns and "score" in sent_7d.columns:
        for sec, grp in sent_7d.groupby("sector"):
            mean_val = _mean_non_null(grp["score"].tolist())
            if mean_val is not None:
                sent_by_sector[str(sec)] = mean_val

    rubros = (rubros_catalog or {}).get("rubros") or {}
    sector_ids = list(rubros.keys()) if rubros else sorted({r["sector"] for r in ticker_records})
    if any(r["sector"] == "general" for r in ticker_records) and "general" not in sector_ids:
        sector_ids.append("general")

    if sector_filter:
        clean_filter = sector_filter.strip()
        if clean_filter not in sector_ids:
            raise ValueError(
                f"Rubro desconocido '{clean_filter}'. Disponibles: {sector_ids}"
            )
        sector_ids = [clean_filter]
        ticker_records = [r for r in ticker_records if r["sector"] == clean_filter]
        recent_events = [e for e in recent_events if clean_filter in e["sectors"]]
        for w_key in list(corr_result["matrices"].keys()):
            corr_result["matrices"][w_key] = {
                k: v
                for k, v in corr_result["matrices"][w_key].items()
                if k == clean_filter
            }
        corr_result["insufficient_data"] = [
            item for item in corr_result["insufficient_data"] if item["sector"] == clean_filter
        ]

    sector_summary: list[dict[str, Any]] = []
    for sec_id in sector_ids:
        meta = rubros.get(sec_id) or {}
        expected_tickers = [str(t).upper() for t in meta.get("etfs_investigacion") or []]
        sec_tickers = [r for r in ticker_records if r["sector"] == sec_id]
        present_tickers = [r["ticker"] for r in sec_tickers]
        in_policy = bool(
            meta.get("estado") == "aprobado_politica"
            or (set(expected_tickers or present_tickers) & policy_tickers)
        )
        sector_summary.append(
            {
                "sector": sec_id,
                "nombre": str(meta.get("nombre", sec_id)),
                "estado": str(meta.get("estado", "sin_catalogo")),
                "en_politica": in_policy,
                "tickers_con_datos": len(sec_tickers),
                "tickers_totales": len(expected_tickers) if expected_tickers else len(sec_tickers),
                "tickers": present_tickers,
                "ret_1d": _mean_non_null([r["ret_1d"] for r in sec_tickers]),
                "ret_5d": _mean_non_null([r["ret_5d"] for r in sec_tickers]),
                "ret_20d": _mean_non_null([r["ret_20d"] for r in sec_tickers]),
                "ret_60d": _mean_non_null([r["ret_60d"] for r in sec_tickers]),
                "rel_volume_20d": _mean_non_null([r["rel_volume_20d"] for r in sec_tickers]),
                "sentiment_score": sent_by_sector.get(sec_id),
                "events_30d": event_count_by_sector.get(sec_id, 0),
                "event_sentiment_30d": _mean_non_null(event_sent_by_sector.get(sec_id, []), decimals=4),
                "drivers_causales": meta.get("drivers_causales") or {},
            }
        )

    missing_60d = sorted(
        r["ticker"] for r in ticker_records if r["ret_60d"] is None
    )

    return {
        "schema_version": 1,
        "as_of": effective_as_of.isoformat(),
        "source": source,
        "policy_base_currency": policy_base_currency,
        "sector_summary": sector_summary,
        "ticker_heatmap": ticker_records,
        "correlations": {
            **corr_result["matrices"],
            "series_meta": corr_result["series_meta"],
        },
        "recent_events": recent_events,
        "data_quality": {
            "tickers_sin_ret_60d": missing_60d,
            "correlaciones_insuficientes": corr_result["insufficient_data"],
            "exogenous_series_count": len(corr_result["series_meta"]),
            "events_window_days": 30,
            "sentiment_window_days": 7,
        },
    }


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "N/D"
    return f"{val * 100:+.2f}%"


def _fmt_num(val: float | None, decimals: int = 2) -> str:
    if val is None:
        return "N/D"
    return f"{val:.{decimals}f}"


def _fmt_corr(val: float | None) -> str:
    if val is None:
        return "N/D"
    return f"{val:+.3f}"


def _format_ascii_table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))

    def _join(cells: list[str]) -> str:
        return " | ".join(cells[i].ljust(widths[i]) for i in range(len(headers)))

    sep = "-+-".join("-" * w for w in widths)
    lines = [_join(headers), sep]
    lines.extend(_join(r) for r in rows)
    return "\n".join(lines)


def _format_md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def render_heatmap_cli_table(payload: dict[str, Any]) -> str:
    """Renderiza el mapa de calor y correlaciones en tablas legibles para CLI."""
    lines = [
        f"MAPA DE CALOR MULTI-RUBRO | as_of={payload['as_of']} | source={payload['source']} | base={payload['policy_base_currency']}",
        "",
    ]

    sec_headers = [
        "Rubro",
        "Estado",
        "Tickers",
        "1D",
        "5D",
        "20D",
        "60D",
        "RelVol20",
        "Sent7d",
        "Ev30d",
    ]
    sec_rows = [
        [
            s["sector"],
            "POLITICA" if s["en_politica"] else s["estado"],
            f"{s['tickers_con_datos']}/{s['tickers_totales']}",
            _fmt_pct(s["ret_1d"]),
            _fmt_pct(s["ret_5d"]),
            _fmt_pct(s["ret_20d"]),
            _fmt_pct(s["ret_60d"]),
            _fmt_num(s["rel_volume_20d"]),
            _fmt_num(s["sentiment_score"], 3),
            str(s["events_30d"]),
        ]
        for s in payload.get("sector_summary", [])
    ]
    lines.append(_format_ascii_table(sec_headers, sec_rows))

    series_ids = sorted((payload.get("correlations") or {}).get("series_meta", {}).keys())
    if series_ids:
        for w_key in ("30d", "90d"):
            matrix = (payload.get("correlations") or {}).get(w_key, {})
            if not matrix:
                continue
            lines.extend(["", f"CORRELACIONES MÓVILES ({w_key})"])
            c_headers = ["Rubro", *series_ids]
            c_rows = [
                [sec, *[_fmt_corr(matrix[sec].get(sid)) for sid in series_ids]]
                for sec in sorted(matrix.keys())
            ]
            lines.append(_format_ascii_table(c_headers, c_rows))

    events = payload.get("recent_events", [])
    if events:
        lines.extend(["", f"EVENTOS RECIENTES (30d, total={len(events)})"])
        for ev in events[:10]:
            sectors_txt = ",".join(ev["sectors"]) or "-"
            lines.append(
                f"- [{ev['date']}] ({ev['domain']}/{ev['region']}) [{sectors_txt}] "
                f"sev={ev['severity']:.2f} sent={ev['sentiment_score']:+.2f} | {ev['summary']}"
            )

    return "\n".join(lines)


def render_heatmap_markdown(payload: dict[str, Any]) -> str:
    """Exporta mapa de calor y correlaciones en Markdown determinista para RAG/LLM."""
    lines = [
        f"# Mapa de Calor Multi-Rubro ({payload['as_of']})",
        "",
        f"- **Fuente:** `{payload['source']}`",
        f"- **Moneda base política:** `{payload['policy_base_currency']}`",
        "",
        "## 1. Resumen por Rubro",
        "",
    ]

    sec_headers = [
        "Rubro",
        "Estado",
        "Tickers",
        "Ret 1D",
        "Ret 5D",
        "Ret 20D",
        "Ret 60D",
        "RelVol 20d",
        "Sentimiento 7d",
        "Eventos 30d",
    ]
    sec_rows = [
        [
            f"`{s['sector']}`",
            "aprobado_politica" if s["en_politica"] else s["estado"],
            f"{s['tickers_con_datos']}/{s['tickers_totales']}",
            _fmt_pct(s["ret_1d"]),
            _fmt_pct(s["ret_5d"]),
            _fmt_pct(s["ret_20d"]),
            _fmt_pct(s["ret_60d"]),
            _fmt_num(s["rel_volume_20d"]),
            _fmt_num(s["sentiment_score"], 3),
            str(s["events_30d"]),
        ]
        for s in payload.get("sector_summary", [])
    ]
    lines.append(_format_md_table(sec_headers, sec_rows))

    tickers = payload.get("ticker_heatmap", [])
    if tickers:
        lines.extend(["", "## 2. Detalle por Ticker", ""])
        t_headers = [
            "Rubro",
            "Ticker",
            "Política",
            "Últ. Cierre",
            "Ret 1D",
            "Ret 5D",
            "Ret 20D",
            "Ret 60D",
            "RelVol 20d",
        ]
        t_rows = [
            [
                f"`{r['sector']}`",
                f"`{r['ticker']}`",
                "sí" if r["en_politica"] else "no",
                _fmt_num(r["last_close"], 2),
                _fmt_pct(r["ret_1d"]),
                _fmt_pct(r["ret_5d"]),
                _fmt_pct(r["ret_20d"]),
                _fmt_pct(r["ret_60d"]),
                _fmt_num(r["rel_volume_20d"]),
            ]
            for r in tickers
        ]
        lines.append(_format_md_table(t_headers, t_rows))

    series_meta = (payload.get("correlations") or {}).get("series_meta", {})
    series_ids = sorted(series_meta.keys())
    if series_ids:
        lines.extend(["", "## 3. Correlaciones Móviles con Variables Exógenas", ""])
        for w_key in ("30d", "90d"):
            matrix = (payload.get("correlations") or {}).get(w_key, {})
            if not matrix:
                continue
            lines.extend([f"### Ventana {w_key}", ""])
            c_headers = ["Rubro", *series_ids]
            c_rows = [
                [f"`{sec}`", *[_fmt_corr(matrix[sec].get(sid)) for sid in series_ids]]
                for sec in sorted(matrix.keys())
            ]
            lines.append(_format_md_table(c_headers, c_rows))
            lines.append("")

    events = payload.get("recent_events", [])
    lines.extend(["## 4. Eventos Catalizadores Recientes (30d)", ""])
    if not events:
        lines.append("- Sin eventos registrados en la ventana de 30 días.")
    else:
        for ev in events:
            sectors_txt = ", ".join(ev["sectors"]) or "general"
            lines.append(
                f"- **{ev['date']}** (`{ev['domain']}` / `{ev['region']}` | rubros: `{sectors_txt}` | "
                f"severidad={ev['severity']:.2f}, sentimiento={ev['sentiment_score']:+.2f}): {ev['summary']}"
            )

    dq = payload.get("data_quality") or {}
    lines.extend(
        [
            "",
            "## 5. Calidad de Datos (Point-in-Time)",
            "",
            f"- Tickers sin historia 60D: `{dq.get('tickers_sin_ret_60d') or []}`",
            f"- Celdas de correlación insuficientes/varianza cero: `{len(dq.get('correlaciones_insuficientes') or [])}`",
            f"- Series exógenas activas: `{dq.get('exogenous_series_count', 0)}`",
        ]
    )
    return "\n".join(lines)


def render_heatmap_json(payload: dict[str, Any]) -> str:
    """Serializa el mapa de calor en JSON estricto y determinista."""
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
