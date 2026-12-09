"""Pruebas unitarias 100% offline para ingesta exógena, masas, eventos y TimescaleDB."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.db.schema import connect_sqlite, init_market_db
from src.db.timescale import (
    compute_sector_heatmap_dataframe,
    sync_market_sqlite_to_timescale,
    upsert_exogenous_series,
)
from src.engine.crowd_metrics import (
    compute_crowd_metrics,
    compute_crowd_metrics_with_report,
    validate_exogenous_data_quality,
)
from src.jobs.sync_exogenous import (
    extract_fred_series_from_rubros,
    fetch_fred_series,
    fetch_noaa_oni,
    load_event_catalysts_file,
    main as sync_exogenous_main,
    parse_noaa_oni_payload,
    query_events_point_in_time,
    sync_exogenous,
    upsert_event_catalysts_sqlite,
)
from src.jobs.sync_market import upsert_prices
from src.jobs.sync_timescale import main as sync_timescale_main

ROOT_DIR = Path(__file__).resolve().parent.parent
FIXTURES_DIR = ROOT_DIR / "tests" / "fixtures"
RUBROS_YAML = ROOT_DIR / "config" / "rubros.yaml"
NOAA_FIXTURE = FIXTURES_DIR / "sample_noaa_oni.txt"
EVENTS_FIXTURE = FIXTURES_DIR / "sample_event_catalysts.json"


class _FakeFredClient:
    def __init__(self, series_map: dict[str, pd.Series], *, fail_once: set[str] | None = None) -> None:
        self.series_map = series_map
        self.fail_once = set(fail_once or ())
        self.calls: list[tuple[str, str | None, str | None]] = []

    def get_series(
        self,
        series_id: str,
        observation_start: str | None = None,
        observation_end: str | None = None,
    ) -> pd.Series:
        self.calls.append((series_id, observation_start, observation_end))
        if series_id in self.fail_once:
            self.fail_once.remove(series_id)
            raise RuntimeError(f"Error transitorio FRED para {series_id}")
        return self.series_map.get(series_id, pd.Series(dtype=float))


class _FakePgCursor:
    def __init__(self, log: list[dict[str, Any]]) -> None:
        self._log = log

    def execute(self, sql: str, params: Any = None) -> None:
        self._log.append({"op": "execute", "sql": sql, "params": params})

    def executemany(self, sql: str, seq_of_params: list[tuple[Any, ...]]) -> None:
        self._log.append({"op": "executemany", "sql": sql, "rows": list(seq_of_params)})

    def __enter__(self) -> _FakePgCursor:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


class _FakePgConn:
    def __init__(self) -> None:
        self.ops: list[dict[str, Any]] = []
        self.commits = 0

    def cursor(self) -> _FakePgCursor:
        return _FakePgCursor(self.ops)

    def commit(self) -> None:
        self.commits += 1


def _build_synthetic_prices(days: int = 25) -> list[dict[str, Any]]:
    dates = pd.date_range("2026-09-15", periods=days, freq="D")
    rows: list[dict[str, Any]] = []
    for i, d in enumerate(dates):
        dt_str = d.strftime("%Y-%m-%d")
        # tecnologia: IUIT sube constante, SMH alterna y sube fuerte al final
        rows.append(
            {
                "ticker": "IUIT",
                "date": dt_str,
                "close": 100.0 * (1.005**i),
                "adj_close": 100.0 * (1.005**i),
                "volume": 1000.0 if i < days - 1 else 2500.0,
                "currency": "USD",
                "source": "synthetic",
            }
        )
        rows.append(
            {
                "ticker": "SMH",
                "date": dt_str,
                "close": 200.0 * (1.002**i) * (1.03 if i == days - 1 else 1.0),
                "adj_close": 200.0 * (1.002**i) * (1.03 if i == days - 1 else 1.0),
                "volume": 2000.0,
                "currency": "USD",
                "source": "synthetic",
            }
        )
        # mineria_metales: IGLN cae en el último día
        rows.append(
            {
                "ticker": "IGLN",
                "date": dt_str,
                "close": 50.0 if i < days - 1 else 48.0,
                "adj_close": 50.0 if i < days - 1 else 48.0,
                "volume": 500.0,
                "currency": "USD",
                "source": "synthetic",
            }
        )
    return rows


def test_market_db_schema_exogenous_delete_mode_y_ro_views(tmp_path: Path) -> None:
    market_db = tmp_path / "market.db"
    init_market_db(market_db)

    with connect_sqlite(market_db, read_only=True) as conn:
        mode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
        assert mode == "delete"
        tables = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')"
            ).fetchall()
        }
        assert {
            "exogenous_series",
            "crowd_sentiment",
            "event_catalysts",
            "v_exogenous_latest",
            "v_crowd_sentiment_latest",
            "v_event_catalysts",
        }.issubset(tables)

    assert not Path(f"{market_db}-wal").exists()
    assert not Path(f"{market_db}-shm").exists()


def test_fred_extraction_retries_dry_run_e_idempotencia(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    series_list = extract_fred_series_from_rubros(RUBROS_YAML)
    for expected in ("FEDFUNDS", "T10Y2Y", "VIXCLS", "DGS10", "CPIAUCSL", "DCOILWTICO"):
        assert expected in series_list

    # Sin FRED_API_KEY ni cliente inyectado omite FRED de forma segura.
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    no_key = fetch_fred_series(["FEDFUNDS"])
    assert no_key["rows"] == []
    assert no_key["skipped_reason"] == "FRED_API_KEY ausente"

    fake_fred = _FakeFredClient(
        {
            "FEDFUNDS": pd.Series(
                [4.50, float("nan"), 4.25],
                index=pd.to_datetime(["2026-10-01", "2026-10-05", "2026-10-20"]),
            ),
            "T10Y2Y": pd.Series(
                [0.18, 0.22],
                index=pd.to_datetime(["2026-10-10", "2026-10-12"]),
            ),
            "VIXCLS": pd.Series(
                [16.4],
                index=pd.to_datetime(["2026-10-12"]),
            ),
            "DGS10": pd.Series([4.15], index=pd.to_datetime(["2026-10-12"])),
            "CPIAUCSL": pd.Series([315.2], index=pd.to_datetime(["2026-10-01"])),
            "DCOILWTICO": pd.Series([71.5], index=pd.to_datetime(["2026-10-12"])),
        },
        fail_once={"VIXCLS"},
    )
    fred_res = fetch_fred_series(
        ["FEDFUNDS", "T10Y2Y", "VIXCLS", "DGS10", "CPIAUCSL", "DCOILWTICO"],
        fred_client=fake_fred,
        as_of="2026-10-12",
        base_backoff=0.0,
        request_delay=0.0,
    )
    # 2026-10-20 y NaN quedan excluidos; VIXCLS se recupera tras reintento.
    assert len(fred_res["rows"]) == 7
    assert {r["series_id"] for r in fred_res["rows"]} == {
        "FEDFUNDS",
        "T10Y2Y",
        "VIXCLS",
        "DGS10",
        "CPIAUCSL",
        "DCOILWTICO",
    }
    assert all(r["date"] <= "2026-10-12" for r in fred_res["rows"])

    market_db = tmp_path / "market.db"
    dry = sync_exogenous(
        db_path=market_db,
        rubros_path=RUBROS_YAML,
        as_of="2026-10-12",
        fred_series=["FEDFUNDS", "T10Y2Y", "VIXCLS", "DGS10", "CPIAUCSL", "DCOILWTICO"],
        fred_client=fake_fred,
        skip_noaa=True,
        skip_crowd=True,
        dry_run=True,
    )
    assert dry["exogenous_inserted"] == 7
    assert not market_db.exists()

    first = sync_exogenous(
        db_path=market_db,
        rubros_path=RUBROS_YAML,
        as_of="2026-10-12",
        fred_series=["FEDFUNDS", "T10Y2Y", "VIXCLS", "DGS10", "CPIAUCSL", "DCOILWTICO"],
        fred_client=fake_fred,
        skip_noaa=True,
        skip_crowd=True,
        dry_run=False,
    )
    assert first["exogenous_inserted"] == 7
    assert first["exogenous_updated"] == 0

    second = sync_exogenous(
        db_path=market_db,
        rubros_path=RUBROS_YAML,
        as_of="2026-10-12",
        fred_series=["FEDFUNDS", "T10Y2Y", "VIXCLS", "DGS10", "CPIAUCSL", "DCOILWTICO"],
        fred_client=fake_fred,
        skip_noaa=True,
        skip_crowd=True,
        dry_run=False,
    )
    assert second["exogenous_inserted"] == 0
    assert second["exogenous_updated"] == 7

    with connect_sqlite(market_db, read_only=True) as conn:
        assert conn.execute("SELECT COUNT(*) FROM exogenous_series").fetchone()[0] == 7
        latest = {
            r["series_id"]: r["value"]
            for r in conn.execute("SELECT series_id, value FROM v_exogenous_latest").fetchall()
        }
        assert latest["VIXCLS"] == pytest.approx(16.4)
        assert latest["DCOILWTICO"] == pytest.approx(71.5)


def test_noaa_oni_parsing_cache_en_tmp_y_reintentos(tmp_path: Path) -> None:
    ascii_text = NOAA_FIXTURE.read_text(encoding="utf-8")
    # SON 2026 (-99.90) debe descartarse; ASO 2026 -> 2026-11-01 queda fuera si as_of=2026-10-15.
    parsed = parse_noaa_oni_payload(ascii_text, as_of="2026-10-15")
    assert all(r["series_id"] == "ONI_ENSO" and r["domain"] == "clima" for r in parsed)
    assert all(r["date"] <= "2026-10-15" for r in parsed)
    dates_vals = {r["date"]: r["value"] for r in parsed}
    assert dates_vals["2026-01-01"] == pytest.approx(-0.45)  # OND 2025 sin look-ahead
    assert dates_vals["2026-10-01"] == pytest.approx(1.25)   # JAS 2026
    assert "2026-11-01" not in dates_vals
    assert "2026-12-01" not in dates_vals

    # Soporte CSV y JSON también sin centinelas -99.9.
    csv_rows = parse_noaa_oni_payload("seas,yr,anom\nDJF,2026,0.20\nJFM,2026,-99.9\n")
    assert len(csv_rows) == 1 and csv_rows[0]["date"] == "2026-03-01"
    json_rows = parse_noaa_oni_payload(
        json.dumps([{"date": "2026-08-01", "oni": 0.95}, {"date": "2026-09-01", "oni": -999}])
    )
    assert len(json_rows) == 1 and json_rows[0]["value"] == pytest.approx(0.95)

    # Descarga con 1 fallo transitorio + caché reutilizada en la segunda llamada.
    http_calls = {"count": 0}

    def flaky_http_getter(url: str, timeout: int = 20) -> str:
        http_calls["count"] += 1
        if http_calls["count"] == 1:
            raise TimeoutError("NOAA temporalmente ocupado")
        return ascii_text

    cache_dir = tmp_path / "noaa_cache"
    res1 = fetch_noaa_oni(
        cache_dir=cache_dir,
        cache_ttl_seconds=3600,
        base_backoff=0.0,
        as_of="2026-10-15",
        http_getter=flaky_http_getter,
    )
    assert res1["cache_hit"] is False
    assert http_calls["count"] == 2
    assert len(res1["rows"]) == 7

    res2 = fetch_noaa_oni(
        cache_dir=cache_dir,
        cache_ttl_seconds=3600,
        base_backoff=0.0,
        as_of="2026-10-15",
        http_getter=flaky_http_getter,
    )
    assert res2["cache_hit"] is True
    assert http_calls["count"] == 2
    assert res2["rows"] == res1["rows"]


def test_crowd_metrics_determinista_point_in_time_y_sin_imputacion() -> None:
    prices_list = _build_synthetic_prices(days=25)
    df = pd.DataFrame(prices_list)
    sector_map = {"IUIT": "tecnologia", "SMH": "tecnologia", "IGLN": "mineria_metales"}

    as_of_cut = "2026-10-08"
    report_cut = compute_crowd_metrics_with_report(
        df,
        ticker_to_sector=sector_map,
        as_of=as_of_cut,
        window=20,
    )
    rows_cut = report_cut["rows"]
    assert report_cut["diagnostics"]["future_rows_filtered"] > 0
    assert all(r["date"] <= as_of_cut for r in rows_cut)
    assert all(-1.0 <= r["score"] <= 1.0 for r in rows_cut)
    assert all(math.isfinite(r["score"]) for r in rows_cut)

    # Invariancia point-in-time: si truncamos el DataFrame antes de calcular, las filas <= as_of son idénticas.
    df_only_past = df[df["date"] <= as_of_cut].copy()
    rows_past = compute_crowd_metrics(df_only_past, ticker_to_sector=sector_map, window=20)
    assert rows_cut == rows_past

    # Con historia < 20 días no debe fabricar rel_volume_20d ni sector_zscore.
    short_df = df.groupby("ticker").head(10).reset_index(drop=True)
    short_report = compute_crowd_metrics_with_report(
        short_df,
        ticker_to_sector=sector_map,
        window=20,
    )
    short_metrics = {r["metric_name"] for r in short_report["rows"]}
    assert "breadth" in short_metrics
    assert "rel_volume_20d" not in short_metrics
    assert "sector_zscore" not in short_metrics
    assert set(short_report["diagnostics"]["insufficient_history"]["rel_volume_20d"]) == {
        "IGLN",
        "IUIT",
        "SMH",
    }

    # Con 25 días sí produce breadth, rel_volume_20d (> 2x para IUIT) y sector_zscore.
    full_rows = compute_crowd_metrics(df, ticker_to_sector=sector_map, window=20)
    last_date = df["date"].max()
    iuit_vol = [
        r
        for r in full_rows
        if r["date"] == last_date and r["ticker"] == "IUIT" and r["metric_name"] == "rel_volume_20d"
    ][0]
    assert iuit_vol["raw_value"] > 2.0
    assert iuit_vol["score"] > 0.5

    tech_z = [
        r
        for r in full_rows
        if r["date"] == last_date and r["sector"] == "tecnologia" and r["metric_name"] == "sector_zscore"
    ]
    assert len(tech_z) == 1
    assert tech_z[0]["raw_value"] > 1.0

    tech_breadth = [
        r
        for r in full_rows
        if r["date"] == last_date and r["sector"] == "tecnologia" and r["metric_name"] == "breadth"
    ][0]
    assert tech_breadth["raw_value"] == pytest.approx(1.0)
    assert tech_breadth["score"] == pytest.approx(1.0)


def test_event_catalysts_idempotencia_csv_json_y_filtro_point_in_time(tmp_path: Path) -> None:
    events = load_event_catalysts_file(EVENTS_FIXTURE)
    assert len(events) == 4
    # El evento sin event_id recibe un ID determinista estable.
    assert events[1]["event_id"].startswith("ev-")
    assert events[1]["event_id"] == load_event_catalysts_file(EVENTS_FIXTURE)[1]["event_id"]

    market_db = tmp_path / "market.db"
    first = upsert_event_catalysts_sqlite(market_db, events, as_of="2026-10-15")
    assert first == {"inserted": 3, "updated": 0, "filtered_future": 1}

    second = upsert_event_catalysts_sqlite(market_db, events, as_of="2026-10-15")
    assert second == {"inserted": 0, "updated": 3, "filtered_future": 1}

    # También soporta CSV con sectores separados por ';'.
    csv_path = tmp_path / "events.csv"
    csv_path.write_text(
        "date,domain,region,sectors,severity,sentiment_score,summary,source\n"
        "2026-10-11,regulatorio,EU,finanzas;energia,0.5,-0.2,Nueva directiva de reporte climático,eur_lex\n",
        encoding="utf-8",
    )
    csv_events = load_event_catalysts_file(csv_path)
    assert csv_events[0]["sectors"] == ["energia", "finanzas"]
    upsert_event_catalysts_sqlite(market_db, csv_events, as_of="2026-10-15")

    # Consulta point-in-time estricta en :ro.
    ev_upto_10 = query_events_point_in_time(market_db, as_of="2026-10-10")
    assert [e["date"] for e in ev_upto_10] == ["2026-10-05", "2026-10-10"]
    ev_climate = query_events_point_in_time(
        market_db,
        as_of="2026-10-15",
        sectors=["agro_alimentos"],
        domains=["climatico"],
    )
    assert len(ev_climate) == 1
    assert ev_climate[0]["region"] == "LATAM"

    # Heatmap también filtra eventos/sentimiento por as_of.
    prices_df = pd.DataFrame(_build_synthetic_prices(days=25))
    heatmap = compute_sector_heatmap_dataframe(
        prices_df,
        events_df=pd.DataFrame(events),
        ticker_to_sector={"IUIT": "tecnologia", "SMH": "tecnologia", "IGLN": "mineria_metales"},
        as_of="2026-10-08",
    )
    tech_row = heatmap.loc[heatmap["ticker"] == "IUIT"].iloc[0]
    min_row = heatmap.loc[heatmap["ticker"] == "IGLN"].iloc[0]
    assert tech_row["as_of_date"] == "2026-10-08"
    assert tech_row["events_30d"] == 1  # solo 2026-10-05
    assert min_row["events_30d"] == 0   # 2026-10-10 es posterior a 2026-10-08


def test_sync_completo_sqlite_ro_a_timescaledb_y_clis(tmp_path: Path) -> None:
    market_db = tmp_path / "market.db"
    upsert_prices(market_db, _build_synthetic_prices(days=25))

    fake_fred = _FakeFredClient(
        {
            "FEDFUNDS": pd.Series([4.50], index=pd.to_datetime(["2026-10-05"])),
            "VIXCLS": pd.Series([15.2], index=pd.to_datetime(["2026-10-09"])),
        }
    )
    noaa_text = NOAA_FIXTURE.read_text(encoding="utf-8")
    fake_pg = _FakePgConn()

    rc_exo = sync_exogenous_main(
        [
            "--db",
            str(market_db),
            "--rubros",
            str(RUBROS_YAML),
            "--as-of",
            "2026-10-09",
            "--events-file",
            str(EVENTS_FIXTURE),
            "--cache-dir",
            str(tmp_path / "noaa_cache"),
            "--sync-timescale",
        ],
        fred_client=fake_fred,
        http_getter=lambda _url, timeout=20: noaa_text,
        timescale_conn=fake_pg,
    )
    assert rc_exo == 0

    # Verifica que TimescaleDB recibió las 4 hypertables con ON CONFLICT DO UPDATE y corte as_of.
    tables_written = [op["sql"] for op in fake_pg.ops if op["op"] == "executemany"]
    assert any("sector_prices" in s and "ON CONFLICT (ticker, ts) DO UPDATE" in s for s in tables_written)
    assert any("exogenous_series" in s and "ON CONFLICT (series_id, ts) DO UPDATE" in s for s in tables_written)
    assert any("crowd_sentiment" in s and "ON CONFLICT (sector, ticker, metric_name, ts) DO UPDATE" in s for s in tables_written)
    assert any("event_catalysts" in s and "ON CONFLICT (event_id, ts) DO UPDATE" in s for s in tables_written)

    # Verifica sync_timescale CLI directo con --as-of y --compute-crowd en :ro.
    fake_pg_2 = _FakePgConn()
    rc_ts = sync_timescale_main(
        [
            "--market-db",
            str(market_db),
            "--rubros",
            str(RUBROS_YAML),
            "--as-of",
            "2026-10-08",
            "--compute-crowd",
        ],
        conn=fake_pg_2,
    )
    assert rc_ts == 0

    stats_cut = sync_market_sqlite_to_timescale(
        market_db,
        rubros_path=RUBROS_YAML,
        conn=fake_pg_2,
        as_of="2026-10-08",
        dry_run=True,
    )
    assert stats_cut["prices_synced"] == 24 * 3  # 2026-09-15 .. 2026-10-08 (24 días * 3 tickers)
    assert stats_cut["events_synced"] == 1      # solo 2026-10-05 <= 2026-10-08
    assert stats_cut["crowd_synced"] > 0
    assert stats_cut["exogenous_synced"] > 0

    # upsert_exogenous_series también filtra point-in-time directamente.
    written_exo = upsert_exogenous_series(
        [
            {"ts": "2026-10-05", "series_id": "FEDFUNDS", "domain": "macro", "value": 4.5},
            {"ts": "2026-10-20", "series_id": "FEDFUNDS", "domain": "macro", "value": 4.0},
        ],
        conn=fake_pg_2,
        as_of="2026-10-08",
    )
    assert written_exo == 1


def test_validate_exogenous_data_quality_bloquea_fallos() -> None:
    ok_res = validate_exogenous_data_quality(
        [
            {"series_id": "VIXCLS", "domain": "volatilidad", "date": "2026-10-10", "value": 16.0},
            {"series_id": "ONI_ENSO", "domain": "clima", "date": "2026-10-01", "value": 1.25},
        ],
        as_of="2026-10-12",
        required_series=["VIXCLS", "ONI_ENSO"],
    )
    assert ok_res["status"] == "OK"
    assert ok_res["errors"] == []

    blocked_res = validate_exogenous_data_quality(
        [
            {"series_id": "VIXCLS", "domain": "volatilidad", "date": "2026-09-01", "value": 18.0},
            {"series_id": "FEDFUNDS", "domain": "macro", "date": "2026-10-20", "value": 4.25},
            {"series_id": "DGS10", "domain": "macro", "date": "2026-10-10", "value": float("nan")},
        ],
        as_of="2026-10-12",
        required_series=["VIXCLS", "ONI_ENSO"],
    )
    assert blocked_res["status"] == "BLOQUEADO"
    joined = " | ".join(blocked_res["errors"])
    assert "antigüedad" in joined
    assert "look-ahead" in joined
    assert "no finito" in joined
    assert "ONI_ENSO" in joined
