"""Ingesta gratuita e idempotente de series exógenas, masas y eventos hacia market.db."""

from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import os
import time
import urllib.request
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import pandas as pd
import yaml
from dotenv import load_dotenv

from src.db.schema import connect_sqlite, init_market_db, resolve_market_db_path
from src.db.timescale import (
    DEFAULT_RUBROS_PATH,
    build_ticker_sector_map,
    load_sector_catalog,
    sync_market_sqlite_to_timescale,
)
from src.engine.crowd_metrics import (
    DEFAULT_CROWD_WINDOW,
    compute_crowd_metrics_with_report,
    filter_point_in_time,
    is_finite_number,
    parse_iso_date,
)

DEFAULT_NOAA_ONI_URL = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"
DEFAULT_NOAA_CACHE_DIR = Path("/tmp/noaa_cache")
DEFAULT_NOAA_CACHE_TTL_SECONDS = 21600
DEFAULT_MAX_RETRIES = 3

VALID_EVENT_DOMAINS = frozenset(
    {"politico", "climatico", "macro", "regulatorio", "sectorial"}
)

FRED_SERIES_META: dict[str, tuple[str, str]] = {
    "VIXCLS": ("volatilidad", "index"),
    "DCOILWTICO": ("commodity", "USD/bbl"),
    "DCOILBRENTEU": ("commodity", "USD/bbl"),
    "PFOODINDEXM": ("commodity", "index"),
    "DTWEXBGS": ("fx", "index"),
    "FEDFUNDS": ("macro", "pct"),
    "T10Y2Y": ("macro", "pct"),
    "DGS10": ("macro", "pct"),
    "DGS2": ("macro", "pct"),
    "DFII10": ("macro", "pct"),
    "BAMLH0A0HYM2": ("macro", "pct"),
    "CPIAUCSL": ("macro", "index"),
    "INDPRO": ("macro", "index"),
}

# Mapeo de trimestre móvil NOAA ONI a fecha de disponibilidad segura sin look-ahead.
_NOAA_SEASON_RELEASE_MONTH: dict[str, tuple[int, int]] = {
    "DJF": (3, 0),
    "JFM": (4, 0),
    "FMA": (5, 0),
    "MAM": (6, 0),
    "AMJ": (7, 0),
    "MJJ": (8, 0),
    "JJA": (9, 0),
    "JAS": (10, 0),
    "ASO": (11, 0),
    "SON": (12, 0),
    "OND": (1, 1),
    "NDJ": (2, 1),
}


def extract_fred_series_from_rubros(
    rubros_path: str | Path | None = None,
) -> list[str]:
    """Extrae de config/rubros.yaml el conjunto único y ordenado de series FRED."""
    catalog = load_sector_catalog(rubros_path or DEFAULT_RUBROS_PATH)
    series_set: set[str] = set()
    for meta in (catalog.get("rubros") or {}).values():
        if not isinstance(meta, dict):
            continue
        for sid in meta.get("series_fred") or []:
            clean = str(sid).strip().upper()
            if clean:
                series_set.add(clean)
    return sorted(series_set)


def _call_fred_get_series(
    fred_client: Any,
    series_id: str,
    *,
    start_date: str | None,
    end_date: str | None,
) -> Any:
    kwargs: dict[str, Any] = {}
    if start_date:
        kwargs["observation_start"] = start_date
    if end_date:
        kwargs["observation_end"] = end_date
    if kwargs:
        try:
            return fred_client.get_series(series_id, **kwargs)
        except TypeError:
            return fred_client.get_series(series_id)
    return fred_client.get_series(series_id)


def _fetch_fred_single_with_retries(
    fred_client: Any,
    series_id: str,
    *,
    start_date: str | None,
    end_date: str | None,
    max_retries: int,
    base_backoff: float,
) -> Any:
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            return _call_fred_get_series(
                fred_client,
                series_id,
                start_date=start_date,
                end_date=end_date,
            )
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < max_retries and base_backoff > 0:
                time.sleep(base_backoff * (2**attempt))
    assert last_exc is not None
    raise last_exc


def fetch_fred_series(
    series_ids: Sequence[str],
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    api_key: str | None = None,
    fred_client: Any = None,
    as_of: date | datetime | str | None = None,
    max_retries: int = DEFAULT_MAX_RETRIES,
    base_backoff: float = 1.5,
    request_delay: float = 0.2,
) -> dict[str, Any]:
    """Descarga series macro desde FRED (fredapi) con reintentos y filtro point-in-time."""
    load_dotenv()
    normalized_ids = sorted(
        {str(s).strip().upper() for s in series_ids if str(s).strip()}
    )
    if not normalized_ids:
        return {
            "rows": [],
            "series_requested": [],
            "series_fetched": [],
            "errors": [],
            "skipped_reason": "sin series FRED solicitadas",
        }

    client = fred_client
    if client is None:
        resolved_key = (api_key if api_key is not None else os.getenv("FRED_API_KEY", "")).strip()
        if not resolved_key:
            return {
                "rows": [],
                "series_requested": normalized_ids,
                "series_fetched": [],
                "errors": [],
                "skipped_reason": "FRED_API_KEY ausente",
            }
        from fredapi import Fred

        client = Fred(api_key=resolved_key)

    cutoff = parse_iso_date(as_of) if as_of is not None else None
    effective_end = end_date
    if cutoff is not None and (effective_end is None or parse_iso_date(effective_end) > cutoff):
        effective_end = cutoff.isoformat()

    rows: list[dict[str, Any]] = []
    fetched: list[str] = []
    errors: list[str] = []

    for idx, sid in enumerate(normalized_ids):
        if idx > 0 and request_delay > 0:
            time.sleep(request_delay)
        try:
            series_data = _fetch_fred_single_with_retries(
                client,
                sid,
                start_date=start_date,
                end_date=effective_end,
                max_retries=max_retries,
                base_backoff=base_backoff,
            )
        except Exception as exc:
            errors.append(f"{sid}: {exc}")
            continue

        if series_data is None:
            continue

        domain, unit = FRED_SERIES_META.get(sid, ("macro", ""))
        items = (
            series_data.items()
            if hasattr(series_data, "items")
            else dict(series_data).items()
        )
        sid_count = 0
        for raw_dt, raw_val in items:
            if not is_finite_number(raw_val):
                continue
            try:
                obs_date = parse_iso_date(raw_dt)
            except ValueError:
                continue
            if cutoff is not None and obs_date > cutoff:
                continue
            rows.append(
                {
                    "series_id": sid,
                    "date": obs_date.isoformat(),
                    "domain": domain,
                    "value": float(raw_val),
                    "unit": unit,
                    "source": "fred",
                }
            )
            sid_count += 1
        if sid_count > 0:
            fetched.append(sid)

    rows.sort(key=lambda r: (r["series_id"], r["date"]))
    return {
        "rows": rows,
        "series_requested": normalized_ids,
        "series_fetched": fetched,
        "errors": errors,
        "skipped_reason": None,
    }


def _season_year_to_date(season: str, year: int) -> date:
    key = season.strip().upper()
    if key not in _NOAA_SEASON_RELEASE_MONTH:
        raise ValueError(f"Temporada NOAA desconocida: {season!r}")
    month, year_offset = _NOAA_SEASON_RELEASE_MONTH[key]
    return date(year + year_offset, month, 1)


def _is_valid_noaa_value(raw_val: Any) -> bool:
    if not is_finite_number(raw_val):
        return False
    return abs(float(raw_val)) < 90.0


def parse_noaa_oni_payload(
    raw_text: str,
    *,
    as_of: date | datetime | str | None = None,
) -> list[dict[str, Any]]:
    """Parsea índice NOAA ONI/ENSO desde ASCII CPC, CSV o JSON sin look-ahead."""
    text = raw_text.strip()
    if not text:
        return []

    cutoff = parse_iso_date(as_of) if as_of is not None else None
    parsed: dict[str, dict[str, Any]] = {}

    def _record(obs_date: date, val: float) -> None:
        if cutoff is not None and obs_date > cutoff:
            return
        iso = obs_date.isoformat()
        parsed[iso] = {
            "series_id": "ONI_ENSO",
            "date": iso,
            "domain": "clima",
            "value": float(val),
            "unit": "degC_anomaly",
            "source": "noaa_cpc",
        }

    if text.startswith("{") or text.startswith("["):
        payload = json.loads(text)
        records = payload.get("data", []) if isinstance(payload, dict) else payload
        if not isinstance(records, list):
            raise ValueError("Payload JSON NOAA ONI inválido.")
        for item in records:
            if not isinstance(item, dict):
                continue
            val = item.get("anom", item.get("oni", item.get("value")))
            if not _is_valid_noaa_value(val):
                continue
            if item.get("date") or item.get("ts"):
                obs_date = parse_iso_date(item.get("date") or item.get("ts"))
            elif item.get("seas") and item.get("yr"):
                obs_date = _season_year_to_date(str(item["seas"]), int(item["yr"]))
            else:
                continue
            _record(obs_date, float(val))
    elif "," in text.splitlines()[0]:
        reader = csv.DictReader(text.splitlines())
        for rec in reader:
            norm = {str(k).strip().lower(): v for k, v in rec.items() if k is not None}
            val = norm.get("anom", norm.get("oni", norm.get("value")))
            if not _is_valid_noaa_value(val):
                continue
            if norm.get("date") or norm.get("ts"):
                obs_date = parse_iso_date(norm.get("date") or norm.get("ts"))
            elif norm.get("seas") and norm.get("yr"):
                obs_date = _season_year_to_date(str(norm["seas"]), int(norm["yr"]))
            else:
                continue
            _record(obs_date, float(val))
    else:
        for line in text.splitlines():
            parts = line.split()
            if len(parts) < 4:
                continue
            seas = parts[0].strip().upper()
            if seas not in _NOAA_SEASON_RELEASE_MONTH:
                continue
            try:
                yr = int(parts[1])
                anom = float(parts[-1])
            except ValueError:
                continue
            if not _is_valid_noaa_value(anom):
                continue
            _record(_season_year_to_date(seas, yr), anom)

    return [parsed[k] for k in sorted(parsed)]


def _default_http_getter(url: str, *, timeout: int = 20) -> str:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "fin-agent/1.0 (local-research)"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8")


def _invoke_http_getter(
    http_getter: Callable[..., str],
    url: str,
    *,
    timeout: int,
) -> str:
    sig = inspect.signature(http_getter)
    if "timeout" in sig.parameters:
        return http_getter(url, timeout=timeout)
    return http_getter(url)


def fetch_noaa_oni(
    *,
    url: str = DEFAULT_NOAA_ONI_URL,
    cache_dir: str | Path = DEFAULT_NOAA_CACHE_DIR,
    cache_ttl_seconds: int = DEFAULT_NOAA_CACHE_TTL_SECONDS,
    max_retries: int = DEFAULT_MAX_RETRIES,
    base_backoff: float = 1.5,
    timeout: int = 20,
    as_of: date | datetime | str | None = None,
    http_getter: Callable[..., str] | None = None,
) -> dict[str, Any]:
    """Descarga NOAA ONI/ENSO con reintentos exponenciales y caché en /tmp."""
    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    cache_file = cache_root / "noaa_oni.cache"

    raw_payload: str | None = None
    cache_hit = False

    if cache_file.is_file() and cache_ttl_seconds > 0:
        age_seconds = time.time() - cache_file.stat().st_mtime
        if age_seconds <= cache_ttl_seconds:
            raw_payload = cache_file.read_text(encoding="utf-8")
            cache_hit = True

    if raw_payload is None:
        getter = http_getter or _default_http_getter
        last_exc: Exception | None = None
        for attempt in range(max_retries):
            try:
                raw_payload = _invoke_http_getter(getter, url, timeout=timeout)
                break
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < max_retries and base_backoff > 0:
                    time.sleep(base_backoff * (2**attempt))
        if raw_payload is None:
            assert last_exc is not None
            raise RuntimeError(
                f"Error descargando NOAA ONI tras {max_retries} intentos: {last_exc}"
            ) from last_exc

        tmp_cache = cache_root / f"noaa_oni.{os.getpid()}.tmp"
        tmp_cache.write_text(raw_payload, encoding="utf-8")
        tmp_cache.replace(cache_file)

    rows = parse_noaa_oni_payload(raw_payload, as_of=as_of)
    return {
        "rows": rows,
        "cache_hit": cache_hit,
        "cache_path": str(cache_file),
        "source_url": url,
    }


def make_deterministic_event_id(row: dict[str, Any]) -> str:
    """Calcula un event_id SHA-256 determinista a partir de los atributos causales."""
    obs_date = parse_iso_date(row.get("date") if row.get("date") is not None else row.get("ts"))
    sectors = sorted(
        {str(s).strip() for s in (row.get("sectors") or []) if str(s).strip()}
    )
    canonical = json.dumps(
        {
            "date": obs_date.isoformat(),
            "domain": str(row.get("domain", "")).strip().lower(),
            "region": str(row.get("region", "GLOBAL")).strip().upper(),
            "sectors": sectors,
            "summary": str(row.get("summary", "")).strip(),
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return f"ev-{digest}"


def _parse_sectors_field(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return sorted({str(s).strip() for s in raw if str(s).strip()})
    txt = str(raw).strip()
    if not txt:
        return []
    if txt.startswith("["):
        loaded = json.loads(txt)
        return sorted({str(s).strip() for s in loaded if str(s).strip()})
    sep = ";" if ";" in txt else ","
    return sorted({part.strip() for part in txt.split(sep) if part.strip()})


def _normalize_event_row(row: dict[str, Any]) -> dict[str, Any]:
    raw_dt = row.get("date") if row.get("date") is not None else row.get("ts")
    obs_date = parse_iso_date(raw_dt)
    domain = str(row.get("domain", "")).strip().lower()
    if domain not in VALID_EVENT_DOMAINS:
        raise ValueError(
            f"Dominio de evento inválido {domain!r}; permitidos: {sorted(VALID_EVENT_DOMAINS)}"
        )

    summary = str(row.get("summary", "")).strip()
    if not summary:
        raise ValueError("El evento requiere 'summary' no vacío.")

    severity = float(row.get("severity", 0.0))
    sentiment = float(row.get("sentiment_score", 0.0))
    if not is_finite_number(severity) or not (0.0 <= severity <= 1.0):
        raise ValueError(f"severity fuera de [0, 1]: {severity!r}")
    if not is_finite_number(sentiment) or not (-1.0 <= sentiment <= 1.0):
        raise ValueError(f"sentiment_score fuera de [-1, 1]: {sentiment!r}")

    sectors = _parse_sectors_field(row.get("sectors"))
    raw_meta = row.get("metadata")
    if isinstance(raw_meta, str):
        metadata = json.loads(raw_meta) if raw_meta.strip() else {}
    elif isinstance(raw_meta, dict):
        metadata = raw_meta
    elif raw_meta is None:
        metadata = {}
    else:
        raise ValueError("metadata de evento debe ser dict o JSON.")

    normalized = {
        "date": obs_date.isoformat(),
        "domain": domain,
        "region": str(row.get("region", "GLOBAL")).strip().upper() or "GLOBAL",
        "sectors": sectors,
        "severity": severity,
        "sentiment_score": sentiment,
        "summary": summary,
        "source": str(row.get("source", "rss")).strip() or "rss",
        "metadata": metadata,
    }
    event_id = str(row.get("event_id") or "").strip()
    normalized["event_id"] = event_id or make_deterministic_event_id(normalized)
    return normalized


def load_event_catalysts_file(path: str | Path) -> list[dict[str, Any]]:
    """Carga y valida eventos catalizadores desde JSON o CSV."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"No existe archivo de eventos en '{file_path}'.")

    suffix = file_path.suffix.lower()
    if suffix == ".json":
        raw_items = json.loads(file_path.read_text(encoding="utf-8"))
        if not isinstance(raw_items, list):
            raise ValueError(f"Se esperaba lista JSON en '{file_path}'.")
    elif suffix == ".csv":
        with file_path.open("r", encoding="utf-8", newline="") as fh:
            raw_items = list(csv.DictReader(fh))
    else:
        raise ValueError(f"Formato no soportado para eventos: '{file_path.suffix}'.")

    return [_normalize_event_row(dict(item)) for item in raw_items]


def _count_dry_run_existing(
    db_path: Path,
    exists_sql: str,
    keys: list[tuple[Any, ...]],
) -> dict[str, int]:
    if not keys:
        return {"inserted": 0, "updated": 0}
    if not db_path.is_file():
        return {"inserted": len(keys), "updated": 0}
    updated = 0
    with connect_sqlite(db_path, read_only=True) as conn:
        has_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (exists_sql.split("FROM ")[1].split(" ")[0],),
        ).fetchone()
        if not has_table:
            return {"inserted": len(keys), "updated": 0}
        for key in keys:
            if conn.execute(exists_sql, key).fetchone():
                updated += 1
    return {"inserted": len(keys) - updated, "updated": updated}


def upsert_exogenous_series_sqlite(
    db_path: str | Path | None,
    rows: Iterable[dict[str, Any]],
    *,
    as_of: date | datetime | str | None = None,
    dry_run: bool = False,
) -> dict[str, int]:
    """Inserta o actualiza series exógenas en market.db de forma idempotente."""
    kept_rows, filtered = filter_point_in_time(rows, as_of=as_of, date_key="date")
    normalized: list[tuple[str, str, str, float, str, str]] = []
    seen_keys: set[tuple[str, str]] = set()
    deduped: list[tuple[str, str, str, float, str, str]] = []

    for row in kept_rows:
        sid = str(row["series_id"]).strip().upper()
        obs_date = parse_iso_date(row.get("date") if row.get("date") is not None else row.get("ts")).isoformat()
        val = row.get("value")
        if not sid or not is_finite_number(val):
            continue
        domain = str(row.get("domain", "macro")).strip().lower() or "macro"
        unit = str(row.get("unit", "")).strip()
        source = str(row.get("source", "fred")).strip() or "fred"
        normalized.append((sid, obs_date, domain, float(val), unit, source))

    # Conservar último valor si hay duplicados en el mismo lote.
    for item in reversed(normalized):
        key = (item[0], item[1])
        if key not in seen_keys:
            seen_keys.add(key)
            deduped.append(item)
    deduped.reverse()

    resolved_db = resolve_market_db_path(db_path)
    if dry_run:
        stats = _count_dry_run_existing(
            resolved_db,
            "SELECT 1 FROM exogenous_series WHERE series_id = ? AND date = ?",
            [(r[0], r[1]) for r in deduped],
        )
        return {**stats, "filtered_future": filtered}

    init_market_db(resolved_db)
    if not deduped:
        return {"inserted": 0, "updated": 0, "filtered_future": filtered}

    inserted = 0
    updated = 0
    with connect_sqlite(resolved_db, read_only=False) as conn:
        for rec in deduped:
            existed = conn.execute(
                "SELECT 1 FROM exogenous_series WHERE series_id = ? AND date = ?",
                (rec[0], rec[1]),
            ).fetchone()
            conn.execute(
                """
                INSERT INTO exogenous_series (series_id, date, domain, value, unit, source)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(series_id, date) DO UPDATE SET
                    domain = excluded.domain,
                    value = excluded.value,
                    unit = excluded.unit,
                    source = excluded.source
                """,
                rec,
            )
            if existed:
                updated += 1
            else:
                inserted += 1

    return {"inserted": inserted, "updated": updated, "filtered_future": filtered}


def upsert_crowd_sentiment_sqlite(
    db_path: str | Path | None,
    rows: Iterable[dict[str, Any]],
    *,
    as_of: date | datetime | str | None = None,
    dry_run: bool = False,
) -> dict[str, int]:
    """Inserta o actualiza métricas de comportamiento de masas en market.db."""
    kept_rows, filtered = filter_point_in_time(rows, as_of=as_of, date_key="date")
    deduped_map: dict[tuple[str, str, str, str], tuple[Any, ...]] = {}

    for row in kept_rows:
        sector = str(row["sector"]).strip()
        ticker = str(row.get("ticker", "_SECTOR_")).strip().upper() or "_SECTOR_"
        metric = str(row["metric_name"]).strip()
        obs_date = parse_iso_date(row.get("date") if row.get("date") is not None else row.get("ts")).isoformat()
        score = row.get("score")
        raw_val = row.get("raw_value")
        if not sector or not metric or not is_finite_number(score):
            continue
        if raw_val is not None and not is_finite_number(raw_val):
            continue
        deduped_map[(sector, ticker, metric, obs_date)] = (
            sector,
            ticker,
            metric,
            obs_date,
            float(score),
            float(raw_val) if raw_val is not None else None,
            int(row.get("sample_size", 0)),
            str(row.get("source", "local")).strip() or "local",
        )

    records = list(deduped_map.values())
    resolved_db = resolve_market_db_path(db_path)
    if dry_run:
        stats = _count_dry_run_existing(
            resolved_db,
            "SELECT 1 FROM crowd_sentiment WHERE sector = ? AND ticker = ? AND metric_name = ? AND date = ?",
            [(r[0], r[1], r[2], r[3]) for r in records],
        )
        return {**stats, "filtered_future": filtered}

    init_market_db(resolved_db)
    if not records:
        return {"inserted": 0, "updated": 0, "filtered_future": filtered}

    inserted = 0
    updated = 0
    with connect_sqlite(resolved_db, read_only=False) as conn:
        for rec in records:
            existed = conn.execute(
                """
                SELECT 1 FROM crowd_sentiment
                WHERE sector = ? AND ticker = ? AND metric_name = ? AND date = ?
                """,
                (rec[0], rec[1], rec[2], rec[3]),
            ).fetchone()
            conn.execute(
                """
                INSERT INTO crowd_sentiment (
                    sector, ticker, metric_name, date, score, raw_value, sample_size, source
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(sector, ticker, metric_name, date) DO UPDATE SET
                    score = excluded.score,
                    raw_value = excluded.raw_value,
                    sample_size = excluded.sample_size,
                    source = excluded.source
                """,
                rec,
            )
            if existed:
                updated += 1
            else:
                inserted += 1

    return {"inserted": inserted, "updated": updated, "filtered_future": filtered}


def upsert_event_catalysts_sqlite(
    db_path: str | Path | None,
    rows: Iterable[dict[str, Any]],
    *,
    as_of: date | datetime | str | None = None,
    dry_run: bool = False,
) -> dict[str, int]:
    """Inserta o actualiza eventos catalizadores en market.db con corte point-in-time."""
    kept_rows, filtered = filter_point_in_time(rows, as_of=as_of, date_key="date")
    deduped_map: dict[tuple[str, str], tuple[Any, ...]] = {}

    for row in kept_rows:
        norm = _normalize_event_row(dict(row))
        sectors_json = json.dumps(norm["sectors"], ensure_ascii=False)
        metadata_json = json.dumps(norm["metadata"], ensure_ascii=False, sort_keys=True)
        deduped_map[(norm["event_id"], norm["date"])] = (
            norm["event_id"],
            norm["date"],
            norm["domain"],
            norm["region"],
            sectors_json,
            norm["severity"],
            norm["sentiment_score"],
            norm["summary"],
            norm["source"],
            metadata_json,
        )

    records = list(deduped_map.values())
    resolved_db = resolve_market_db_path(db_path)
    if dry_run:
        stats = _count_dry_run_existing(
            resolved_db,
            "SELECT 1 FROM event_catalysts WHERE event_id = ? AND date = ?",
            [(r[0], r[1]) for r in records],
        )
        return {**stats, "filtered_future": filtered}

    init_market_db(resolved_db)
    if not records:
        return {"inserted": 0, "updated": 0, "filtered_future": filtered}

    inserted = 0
    updated = 0
    with connect_sqlite(resolved_db, read_only=False) as conn:
        for rec in records:
            existed = conn.execute(
                "SELECT 1 FROM event_catalysts WHERE event_id = ? AND date = ?",
                (rec[0], rec[1]),
            ).fetchone()
            conn.execute(
                """
                INSERT INTO event_catalysts (
                    event_id, date, domain, region, sectors_json, severity,
                    sentiment_score, summary, source, metadata_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(event_id, date) DO UPDATE SET
                    domain = excluded.domain,
                    region = excluded.region,
                    sectors_json = excluded.sectors_json,
                    severity = excluded.severity,
                    sentiment_score = excluded.sentiment_score,
                    summary = excluded.summary,
                    source = excluded.source,
                    metadata_json = excluded.metadata_json
                """,
                rec,
            )
            if existed:
                updated += 1
            else:
                inserted += 1

    return {"inserted": inserted, "updated": updated, "filtered_future": filtered}


def query_events_point_in_time(
    db_path: str | Path | None,
    *,
    as_of: date | datetime | str,
    sectors: Sequence[str] | None = None,
    domains: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Consulta eventos desde market.db (:ro) filtrando estrictamente date <= as_of."""
    resolved_db = resolve_market_db_path(db_path)
    if not resolved_db.is_file():
        return []

    cutoff = parse_iso_date(as_of).isoformat()
    norm_domains = {str(d).strip().lower() for d in (domains or []) if str(d).strip()}
    norm_sectors = {str(s).strip() for s in (sectors or []) if str(s).strip()}

    sql = """
        SELECT event_id, date, domain, region, sectors_json, severity,
               sentiment_score, summary, source, metadata_json
        FROM v_event_catalysts
        WHERE date <= ?
    """
    params: list[Any] = [cutoff]
    if norm_domains:
        placeholders = ",".join("?" for _ in norm_domains)
        sql += f" AND domain IN ({placeholders})"
        params.extend(sorted(norm_domains))
    sql += " ORDER BY date ASC, event_id ASC"

    with connect_sqlite(resolved_db, read_only=True) as conn:
        rows = conn.execute(sql, params).fetchall()

    results: list[dict[str, Any]] = []
    for r in rows:
        ev_sectors = json.loads(r["sectors_json"] or "[]")
        if norm_sectors and not (norm_sectors & set(ev_sectors)):
            continue
        results.append(
            {
                "event_id": r["event_id"],
                "date": r["date"],
                "domain": r["domain"],
                "region": r["region"],
                "sectors": ev_sectors,
                "severity": float(r["severity"]),
                "sentiment_score": float(r["sentiment_score"]),
                "summary": r["summary"],
                "source": r["source"],
                "metadata": json.loads(r["metadata_json"] or "{}"),
            }
        )
    return results


def _load_prices_from_sqlite_ro(
    db_path: Path,
    *,
    as_of: date | datetime | str | None,
) -> pd.DataFrame:
    if not db_path.is_file():
        return pd.DataFrame()
    with connect_sqlite(db_path, read_only=True) as conn:
        has_prices = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='prices_daily'"
        ).fetchone()
        if not has_prices:
            return pd.DataFrame()
        if as_of is not None:
            cutoff = parse_iso_date(as_of).isoformat()
            rows = conn.execute(
                """
                SELECT ticker, date, close, adj_close, volume
                FROM prices_daily
                WHERE date <= ?
                ORDER BY ticker ASC, date ASC
                """,
                (cutoff,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT ticker, date, close, adj_close, volume
                FROM prices_daily
                ORDER BY ticker ASC, date ASC
                """
            ).fetchall()
    return pd.DataFrame([dict(r) for r in rows])


def sync_exogenous(
    *,
    db_path: str | Path | None = None,
    rubros_path: str | Path | None = None,
    as_of: date | datetime | str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    fred_series: Sequence[str] | None = None,
    fred_client: Any = None,
    skip_fred: bool = False,
    skip_noaa: bool = False,
    skip_crowd: bool = False,
    noaa_url: str = DEFAULT_NOAA_ONI_URL,
    cache_dir: str | Path = DEFAULT_NOAA_CACHE_DIR,
    cache_ttl_seconds: int = DEFAULT_NOAA_CACHE_TTL_SECONDS,
    http_getter: Callable[..., str] | None = None,
    crowd_window: int = DEFAULT_CROWD_WINDOW,
    events_file: str | Path | None = None,
    event_rows: Iterable[dict[str, Any]] | None = None,
    sync_timescale: bool = False,
    timescale_dsn: str | None = None,
    timescale_conn: Any = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Orquesta ingesta gratuita e idempotente de FRED, NOAA, masas y eventos."""
    load_dotenv()
    resolved_db = resolve_market_db_path(db_path)
    resolved_rubros = Path(rubros_path or DEFAULT_RUBROS_PATH)
    cutoff = parse_iso_date(as_of) if as_of is not None else None

    exo_rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    noaa_cache_hit = False

    if not skip_fred:
        target_series = (
            list(fred_series)
            if fred_series is not None
            else extract_fred_series_from_rubros(resolved_rubros)
        )
        fred_res = fetch_fred_series(
            target_series,
            start_date=start_date,
            end_date=end_date,
            fred_client=fred_client,
            as_of=cutoff,
        )
        exo_rows.extend(fred_res["rows"])
        if fred_res["skipped_reason"]:
            warnings.append(f"FRED omitido: {fred_res['skipped_reason']}")
        warnings.extend(f"FRED error {err}" for err in fred_res["errors"])

    if not skip_noaa:
        noaa_res = fetch_noaa_oni(
            url=noaa_url,
            cache_dir=cache_dir,
            cache_ttl_seconds=cache_ttl_seconds,
            as_of=cutoff,
            http_getter=http_getter,
        )
        exo_rows.extend(noaa_res["rows"])
        noaa_cache_hit = bool(noaa_res["cache_hit"])

    exo_stats = upsert_exogenous_series_sqlite(
        resolved_db,
        exo_rows,
        as_of=cutoff,
        dry_run=dry_run,
    )

    crowd_stats = {"inserted": 0, "updated": 0, "filtered_future": 0}
    crowd_diagnostics: dict[str, Any] = {}
    if not skip_crowd:
        prices_df = _load_prices_from_sqlite_ro(resolved_db, as_of=cutoff)
        sector_map = build_ticker_sector_map(resolved_rubros)
        crowd_res = compute_crowd_metrics_with_report(
            prices_df,
            ticker_to_sector=sector_map,
            as_of=cutoff,
            window=crowd_window,
        )
        crowd_diagnostics = crowd_res["diagnostics"]
        crowd_stats = upsert_crowd_sentiment_sqlite(
            resolved_db,
            crowd_res["rows"],
            as_of=cutoff,
            dry_run=dry_run,
        )

    events_to_load: list[dict[str, Any]] = []
    if events_file is not None:
        events_to_load.extend(load_event_catalysts_file(events_file))
    if event_rows is not None:
        events_to_load.extend(dict(r) for r in event_rows)

    event_stats = upsert_event_catalysts_sqlite(
        resolved_db,
        events_to_load,
        as_of=cutoff,
        dry_run=dry_run,
    )

    timescale_stats: dict[str, int] | None = None
    if sync_timescale and (resolved_db.is_file() or not dry_run):
        timescale_stats = sync_market_sqlite_to_timescale(
            resolved_db,
            dsn=timescale_dsn,
            rubros_path=resolved_rubros,
            conn=timescale_conn,
            as_of=cutoff,
            dry_run=dry_run,
        )

    return {
        "dry_run": dry_run,
        "as_of": cutoff.isoformat() if cutoff else None,
        "exogenous_inserted": exo_stats["inserted"],
        "exogenous_updated": exo_stats["updated"],
        "exogenous_filtered_future": exo_stats["filtered_future"],
        "noaa_cache_hit": noaa_cache_hit,
        "crowd_inserted": crowd_stats["inserted"],
        "crowd_updated": crowd_stats["updated"],
        "crowd_diagnostics": crowd_diagnostics,
        "events_inserted": event_stats["inserted"],
        "events_updated": event_stats["updated"],
        "events_filtered_future": event_stats["filtered_future"],
        "timescale": timescale_stats,
        "warnings": warnings,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ingesta gratuita e idempotente de FRED, NOAA ONI/ENSO, masas y eventos en market.db."
    )
    parser.add_argument("--db", default=None, help="Ruta a market.db.")
    parser.add_argument("--rubros", default=str(DEFAULT_RUBROS_PATH), help="Ruta a config/rubros.yaml.")
    parser.add_argument("--as-of", default=None, help="Fecha de corte point-in-time (YYYY-MM-DD).")
    parser.add_argument("--start-date", default=None, help="Fecha inicial para FRED (YYYY-MM-DD).")
    parser.add_argument("--end-date", default=None, help="Fecha final para FRED (YYYY-MM-DD).")
    parser.add_argument("--events-file", default=None, help="Archivo JSON o CSV de eventos catalizadores.")
    parser.add_argument("--cache-dir", default=str(DEFAULT_NOAA_CACHE_DIR), help="Directorio de caché NOAA en /tmp.")
    parser.add_argument("--skip-fred", action="store_true", help="Omitir ingesta FRED.")
    parser.add_argument("--skip-noaa", action="store_true", help="Omitir ingesta NOAA ONI/ENSO.")
    parser.add_argument("--skip-crowd", action="store_true", help="Omitir cálculo de métricas de masas.")
    parser.add_argument("--crowd-window", type=int, default=DEFAULT_CROWD_WINDOW, help="Ventana rolling para métricas de masas.")
    parser.add_argument("--sync-timescale", action="store_true", help="Sincronizar al finalizar hacia TimescaleDB.")
    parser.add_argument("--dsn", default=None, help="DSN explícito de TimescaleDB.")
    parser.add_argument("--dry-run", action="store_true", help="Calcular cambios sin escribir en market.db ni TimescaleDB.")
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    fred_client: Any = None,
    http_getter: Callable[..., str] | None = None,
    timescale_conn: Any = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    stats = sync_exogenous(
        db_path=args.db,
        rubros_path=args.rubros,
        as_of=args.as_of,
        start_date=args.start_date,
        end_date=args.end_date,
        fred_client=fred_client,
        skip_fred=args.skip_fred,
        skip_noaa=args.skip_noaa,
        skip_crowd=args.skip_crowd,
        cache_dir=args.cache_dir,
        http_getter=http_getter,
        crowd_window=args.crowd_window,
        events_file=args.events_file,
        sync_timescale=args.sync_timescale,
        timescale_dsn=args.dsn,
        timescale_conn=timescale_conn,
        dry_run=args.dry_run,
    )
    mode_tag = "DRY_RUN" if args.dry_run else "SYNCED"
    print(
        f"[sync-exogenous] {mode_tag} "
        f"exo(+{stats['exogenous_inserted']}/~{stats['exogenous_updated']}) "
        f"crowd(+{stats['crowd_inserted']}/~{stats['crowd_updated']}) "
        f"events(+{stats['events_inserted']}/~{stats['events_updated']})"
    )
    for warn in stats["warnings"]:
        print(f"[sync-exogenous] WARN | {warn}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
