"""Pruebas unitarias 100% offline para mapa de calor multi-rubro y correlaciones 30d/90d."""

from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.agent import hybrid_review, llm
from src.db.schema import connect_sqlite, init_market_db
from src.db.timescale import (
    compute_sector_heatmap_dataframe,
    load_analytics_frames_from_sqlite,
    load_analytics_frames_from_timescale,
    load_sector_catalog,
)
from src.engine.sector_heatmap import (
    build_sector_heatmap_payload,
    compute_rolling_exogenous_correlations,
    render_heatmap_cli_table,
    render_heatmap_json,
    render_heatmap_markdown,
)
from src.jobs.sector_heatmap import _load_policy_readonly, main as sector_heatmap_main
from src.jobs.sync_exogenous import (
    upsert_crowd_sentiment_sqlite,
    upsert_event_catalysts_sqlite,
    upsert_exogenous_series_sqlite,
)
from src.jobs.sync_market import upsert_fx_rates, upsert_prices

ROOT_DIR = Path(__file__).resolve().parent.parent
RUBROS_YAML = ROOT_DIR / "config" / "rubros.yaml"
POLICY_YAML = ROOT_DIR / "config" / "politica.yaml"


class _FakePgSelectCursor:
    def __init__(self, tables: dict[str, tuple[list[str], list[tuple[Any, ...]]]], log: list[str]) -> None:
        self._tables = tables
        self._log = log
        self.description: list[tuple[str]] | None = None
        self._rows: list[tuple[Any, ...]] = []

    def execute(self, sql: str, params: Any = None) -> None:
        self._log.append(sql)
        sql_low = sql.lower()
        target = None
        for name in ("sector_prices", "exogenous_series", "crowd_sentiment", "event_catalysts"):
            if f"from {name}" in sql_low:
                target = name
                break
        if target is None:
            self.description = []
            self._rows = []
            return
        cols, all_rows = self._tables[target]
        self.description = [(c,) for c in cols]
        if params:
            cutoff_prefix = str(params[0])[:10]
            self._rows = [r for r in all_rows if str(r[0])[:10] <= cutoff_prefix]
        else:
            self._rows = list(all_rows)

    def fetchall(self) -> list[tuple[Any, ...]]:
        return list(self._rows)

    def __enter__(self) -> _FakePgSelectCursor:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


class _FakePgSelectConn:
    def __init__(self, tables: dict[str, tuple[list[str], list[tuple[Any, ...]]]]) -> None:
        self._tables = tables
        self.queries: list[str] = []

    def cursor(self) -> _FakePgSelectCursor:
        return _FakePgSelectCursor(self._tables, self.queries)


def _build_110d_synthetic_dataset() -> dict[str, Any]:
    dates = pd.bdate_range("2026-07-01", periods=110)
    date_strs = [d.strftime("%Y-%m-%d") for d in dates]

    # Retornos diarios oscilantes deterministas para controlar correlaciones exactas.
    oil_rets = [0.012 if i % 2 == 0 else -0.008 for i in range(110)]
    vix_diffs = [-0.6 if i % 3 == 0 else 0.35 for i in range(110)]

    price_rows: list[dict[str, Any]] = []
    exo_rows: list[dict[str, Any]] = []
    fx_rows: list[dict[str, Any]] = []

    px_vwra = 100.0
    px_iuit = 120.0
    px_copx = 40.0
    px_xle = 80.0
    px_oil = 70.0
    px_fx = 0.2700
    vix_val = 18.0
    dgs10_val = 4.10

    for i, dt_str in enumerate(date_strs):
        if i > 0:
            # renta_variable_global (VWRA) se mueve inversamente al cambio de VIX (corr == -1.0)
            vwra_ret = -0.005 * vix_diffs[i]
            px_vwra *= 1.0 + vwra_ret

            # energia (XLE) se mueve proporcionalmente al petróleo (corr == +1.0)
            px_xle *= 1.0 + oil_rets[i]
            px_oil *= 1.0 + oil_rets[i]

            # tecnologia (IUIT) tendencia positiva suave con ruido determinista
            px_iuit *= 1.0 + (0.003 if i % 4 != 0 else -0.001)

            # mineria_metales (COPX, también proxy de cobre)
            px_copx *= 1.0 + (0.006 if i % 3 != 0 else -0.004)

            px_fx *= 1.0 + (0.001 if i % 5 == 0 else -0.0005)
            vix_val += vix_diffs[i]
            dgs10_val += 0.02 if i % 2 == 0 else -0.015

        vol_xle = 1000.0 if i < 109 else 2500.0
        for ticker, px, vol in (
            ("VWRA", px_vwra, 1500.0),
            ("IUIT", px_iuit, 1200.0),
            ("COPX", px_copx, 900.0),
            ("XLE", px_xle, vol_xle),
        ):
            price_rows.append(
                {
                    "ticker": ticker,
                    "date": dt_str,
                    "open": round(px, 6),
                    "high": round(px, 6),
                    "low": round(px, 6),
                    "close": round(px, 6),
                    "adj_close": round(px, 6),
                    "volume": vol,
                    "currency": "USD",
                    "source": "synthetic",
                }
            )

        fx_rows.append(
            {
                "base_currency": "PEN",
                "quote_currency": "USD",
                "date": dt_str,
                "rate": round(px_fx, 6),
                "source": "synthetic",
            }
        )
        exo_rows.extend(
            [
                {
                    "series_id": "DCOILWTICO",
                    "date": dt_str,
                    "domain": "commodity",
                    "value": round(px_oil, 6),
                    "unit": "USD/bbl",
                    "source": "fred",
                },
                {
                    "series_id": "VIXCLS",
                    "date": dt_str,
                    "domain": "volatilidad",
                    "value": round(vix_val, 6),
                    "unit": "index",
                    "source": "fred",
                },
                {
                    "series_id": "DGS10",
                    "date": dt_str,
                    "domain": "macro",
                    "value": round(dgs10_val, 6),
                    "unit": "pct",
                    "source": "fred",
                },
                {
                    "series_id": "FEDFUNDS",
                    "date": dt_str,
                    "domain": "macro",
                    "value": 4.50 if i < 60 else 4.25,
                    "unit": "pct",
                    "source": "fred",
                },
            ]
        )

    # ONI_ENSO mensual dentro del rango
    for dt_str, val in (
        ("2026-07-01", 0.25),
        ("2026-08-01", 0.55),
        ("2026-09-01", 0.85),
        ("2026-10-01", 1.15),
        ("2026-11-01", 1.35),
    ):
        exo_rows.append(
            {
                "series_id": "ONI_ENSO",
                "date": dt_str,
                "domain": "clima",
                "value": val,
                "unit": "degC_anomaly",
                "source": "noaa_cpc",
            }
        )

    as_of_default = date_strs[-6]  # Deja 5 días futuros para validar corte point-in-time.
    as_of_dt = date.fromisoformat(as_of_default)
    recent_dt = date_strs[-7]
    old_dt = date_strs[0]
    future_dt = date_strs[-1]

    sentiment_rows = [
        {
            "date": recent_dt,
            "sector": "energia",
            "ticker": "_SECTOR_",
            "metric_name": "breadth",
            "score": 0.65,
            "raw_value": 1.0,
            "sample_size": 2,
            "source": "local_prices",
        },
        {
            "date": future_dt,
            "sector": "energia",
            "ticker": "_SECTOR_",
            "metric_name": "breadth",
            "score": -0.99,
            "raw_value": 0.0,
            "sample_size": 2,
            "source": "local_prices",
        },
    ]

    event_rows = [
        {
            "event_id": "ev-energy-opec",
            "date": recent_dt,
            "domain": "politico",
            "region": "GLOBAL",
            "sectors": ["energia"],
            "severity": 0.8,
            "sentiment_score": 0.35,
            "summary": "Recorte coordinado de oferta petrolera.",
            "source": "rss",
        },
        {
            "event_id": "ev-old-ignored",
            "date": old_dt,
            "domain": "macro",
            "region": "US",
            "sectors": ["energia"],
            "severity": 0.5,
            "sentiment_score": -0.5,
            "summary": "Evento antiguo fuera de la ventana de 30 días.",
            "source": "rss",
        },
        {
            "event_id": "ev-future-excluded",
            "date": future_dt,
            "domain": "climatico",
            "region": "LATAM",
            "sectors": ["mineria_metales", "energia"],
            "severity": 0.9,
            "sentiment_score": -0.8,
            "summary": "Evento futuro posterior a as_of que no debe filtrarse.",
            "source": "noaa",
        },
    ]

    return {
        "dates": date_strs,
        "as_of": as_of_dt.isoformat(),
        "last_date": date_strs[-1],
        "prices": price_rows,
        "fx": fx_rows,
        "exogenous": exo_rows,
        "sentiment": sentiment_rows,
        "events": event_rows,
    }


def test_heatmap_retornos_1d_5d_20d_60d_y_historia_insuficiente() -> None:
    ds = _build_110d_synthetic_dataset()
    prices_df = pd.DataFrame(ds["prices"])
    as_of = ds["last_date"]

    heatmap_df = compute_sector_heatmap_dataframe(
        prices_df,
        ticker_to_sector={"VWRA": "renta_variable_global", "XLE": "energia"},
        as_of=as_of,
    )
    xle = heatmap_df.loc[heatmap_df["ticker"] == "XLE"].iloc[0]
    xle_series = prices_df[prices_df["ticker"] == "XLE"].sort_values("date")["close"].reset_index(drop=True)
    assert xle["ret_1d"] == pytest.approx((xle_series.iloc[-1] / xle_series.iloc[-2]) - 1.0, abs=1e-5)
    assert xle["ret_5d"] == pytest.approx((xle_series.iloc[-1] / xle_series.iloc[-6]) - 1.0, abs=1e-5)
    assert xle["ret_20d"] == pytest.approx((xle_series.iloc[-1] / xle_series.iloc[-21]) - 1.0, abs=1e-5)
    assert xle["ret_60d"] == pytest.approx((xle_series.iloc[-1] / xle_series.iloc[-61]) - 1.0, abs=1e-5)
    assert xle["rel_volume_20d"] > 2.0

    # Si hay < 61 observaciones, ret_60d no se fabrica y permanece nulo.
    short_df = prices_df[prices_df["ticker"] == "XLE"].head(30).copy()
    short_heatmap = compute_sector_heatmap_dataframe(short_df)
    assert pd.isna(short_heatmap.iloc[0]["ret_60d"])


def test_correlaciones_moviles_30d_90d_exactas_y_point_in_time() -> None:
    ds = _build_110d_synthetic_dataset()
    prices_df = pd.DataFrame(ds["prices"])
    exo_df = pd.DataFrame(ds["exogenous"])
    sector_map = {
        "VWRA": "renta_variable_global",
        "IUIT": "tecnologia",
        "COPX": "mineria_metales",
        "XLE": "energia",
    }

    res_full = compute_rolling_exogenous_correlations(
        prices_df,
        exo_df,
        ticker_to_sector=sector_map,
        as_of=ds["as_of"],
        windows=(30, 90),
    )
    m30 = res_full["matrices"]["30d"]
    m90 = res_full["matrices"]["90d"]

    assert m30["energia"]["DCOILWTICO"] == pytest.approx(1.0, abs=1e-5)
    assert m90["energia"]["DCOILWTICO"] == pytest.approx(1.0, abs=1e-5)
    assert m30["renta_variable_global"]["VIXCLS"] == pytest.approx(-1.0, abs=1e-5)
    assert m90["renta_variable_global"]["VIXCLS"] == pytest.approx(-1.0, abs=1e-5)
    assert m30["mineria_metales"]["COPPER_PROXY_COPX"] == pytest.approx(1.0, abs=1e-5)
    # FEDFUNDS es constante en los últimos 30 días de as_of -> varianza cero -> None.
    assert m30["energia"]["FEDFUNDS"] is None

    # Invariancia point-in-time: truncar el input a <= as_of produce exactamente el mismo resultado.
    res_past = compute_rolling_exogenous_correlations(
        prices_df[prices_df["date"] <= ds["as_of"]].copy(),
        exo_df[exo_df["date"] <= ds["as_of"]].copy(),
        ticker_to_sector=sector_map,
        windows=(30, 90),
    )
    assert res_full["matrices"] == res_past["matrices"]

    # Historia < 30 días no fabrica correlaciones.
    short_res = compute_rolling_exogenous_correlations(
        prices_df.groupby("ticker").head(20).reset_index(drop=True),
        exo_df,
        ticker_to_sector=sector_map,
        windows=(30, 90),
    )
    assert short_res["matrices"]["30d"]["energia"]["DCOILWTICO"] is None
    assert short_res["matrices"]["90d"]["energia"]["DCOILWTICO"] is None
    assert any(
        item["reason"] == "historia_insuficiente"
        for item in short_res["insufficient_data"]
    )


def test_carga_sqlite_ro_y_timescaledb_con_filtro_point_in_time(tmp_path: Path) -> None:
    ds = _build_110d_synthetic_dataset()
    market_db = tmp_path / "market.db"
    init_market_db(market_db)
    upsert_prices(market_db, ds["prices"])
    upsert_fx_rates(market_db, ds["fx"])
    upsert_exogenous_series_sqlite(market_db, ds["exogenous"])
    upsert_crowd_sentiment_sqlite(market_db, ds["sentiment"])
    upsert_event_catalysts_sqlite(market_db, ds["events"])

    frames = load_analytics_frames_from_sqlite(
        market_db,
        rubros_path=RUBROS_YAML,
        as_of=ds["as_of"],
    )
    assert not frames["prices_df"].empty
    assert frames["prices_df"]["date"].max() <= ds["as_of"]
    assert "FX_PEN_USD" in set(frames["exogenous_df"]["series_id"])
    assert "ONI_ENSO" in set(frames["exogenous_df"]["series_id"])
    assert len(frames["events_df"]) == 2  # excluye ev-future-excluded

    with connect_sqlite(market_db, read_only=True) as conn:
        assert str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower() == "delete"
    assert not Path(f"{market_db}-wal").exists()
    assert not Path(f"{market_db}-shm").exists()

    # Simulación de carga desde TimescaleDB con corte as_of.
    fake_tables = {
        "sector_prices": (
            ["ts", "ticker", "sector", "open", "high", "low", "close", "adj_close", "volume", "currency", "source"],
            [
                (
                    f"{r['date']}T00:00:00+00:00",
                    r["ticker"],
                    "energia" if r["ticker"] == "XLE" else "general",
                    r["open"],
                    r["high"],
                    r["low"],
                    r["close"],
                    r["adj_close"],
                    r["volume"],
                    r["currency"],
                    r["source"],
                )
                for r in ds["prices"]
            ],
        ),
        "exogenous_series": (
            ["ts", "series_id", "domain", "value", "unit", "source"],
            [
                (
                    f"{r['date']}T00:00:00+00:00",
                    r["series_id"],
                    r["domain"],
                    r["value"],
                    r["unit"],
                    r["source"],
                )
                for r in ds["exogenous"]
            ],
        ),
        "crowd_sentiment": (
            ["ts", "sector", "ticker", "metric_name", "score", "raw_value", "sample_size", "source"],
            [
                (
                    f"{r['date']}T00:00:00+00:00",
                    r["sector"],
                    r["ticker"],
                    r["metric_name"],
                    r["score"],
                    r["raw_value"],
                    r["sample_size"],
                    r["source"],
                )
                for r in ds["sentiment"]
            ],
        ),
        "event_catalysts": (
            ["ts", "event_id", "domain", "region", "sectors", "severity", "sentiment_score", "summary", "source", "metadata"],
            [
                (
                    f"{r['date']}T00:00:00+00:00",
                    r["event_id"],
                    r["domain"],
                    r["region"],
                    r["sectors"],
                    r["severity"],
                    r["sentiment_score"],
                    r["summary"],
                    r["source"],
                    {},
                )
                for r in ds["events"]
            ],
        ),
    }
    fake_pg = _FakePgSelectConn(fake_tables)
    ts_frames = load_analytics_frames_from_timescale(conn=fake_pg, as_of=ds["as_of"])
    assert len(fake_pg.queries) == 4
    assert all("WHERE ts <= %s" in q for q in fake_pg.queries)
    assert ts_frames["prices_df"]["date"].max() <= ds["as_of"]
    assert len(ts_frames["events_df"]) == 2


def test_export_cli_json_markdown_reproducible_sin_llm_y_compatible_con_hybrid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Garantiza que el flujo nunca invoca al LLM.
    def _forbid_llm(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("No debe llamarse al LLM al generar el mapa de calor.")

    monkeypatch.setattr(llm, "ask", _forbid_llm)

    ds = _build_110d_synthetic_dataset()
    market_db = tmp_path / "market.db"
    init_market_db(market_db)
    upsert_prices(market_db, ds["prices"])
    upsert_fx_rates(market_db, ds["fx"])
    upsert_exogenous_series_sqlite(market_db, ds["exogenous"])
    upsert_crowd_sentiment_sqlite(market_db, ds["sentiment"])
    upsert_event_catalysts_sqlite(market_db, ds["events"])

    out_json = tmp_path / "out" / "heatmap.json"
    out_md = tmp_path / "out" / "heatmap.md"

    rc1 = sector_heatmap_main(
        [
            "--source",
            "sqlite",
            "--market-db",
            str(market_db),
            "--rubros",
            str(RUBROS_YAML),
            "--policy",
            str(POLICY_YAML),
            "--as-of",
            ds["as_of"],
            "--format",
            "table",
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
        ]
    )
    assert rc1 == 0
    stdout_table = capsys.readouterr().out
    assert "MAPA DE CALOR MULTI-RUBRO" in stdout_table
    assert "CORRELACIONES MÓVILES (30d)" in stdout_table
    assert "CORRELACIONES MÓVILES (90d)" in stdout_table
    assert "FX_PEN_USD" in stdout_table
    assert "ONI_ENSO" in stdout_table

    json_text_1 = out_json.read_text(encoding="utf-8")
    md_text_1 = out_md.read_text(encoding="utf-8")
    payload = json.loads(json_text_1)
    assert payload["as_of"] == ds["as_of"]
    assert payload["policy_base_currency"] == "PEN"
    assert len(payload["recent_events"]) == 1  # solo el evento dentro de los últimos 30 días <= as_of
    assert payload["recent_events"][0]["event_id"] == "ev-energy-opec"

    by_sector = {s["sector"]: s for s in payload["sector_summary"]}
    assert by_sector["renta_variable_global"]["en_politica"] is True
    assert by_sector["energia"]["en_politica"] is False
    assert by_sector["energia"]["sentiment_score"] == pytest.approx(0.65)
    assert by_sector["energia"]["events_30d"] == 1
    assert "# Mapa de Calor Multi-Rubro" in md_text_1
    assert "## 3. Correlaciones Móviles con Variables Exógenas" in md_text_1

    # Segunda ejecución determinista: salida idéntica byte a byte.
    rc2 = sector_heatmap_main(
        [
            "--source",
            "sqlite",
            "--market-db",
            str(market_db),
            "--rubros",
            str(RUBROS_YAML),
            "--policy",
            str(POLICY_YAML),
            "--as-of",
            ds["as_of"],
            "--format",
            "json",
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
        ]
    )
    assert rc2 == 0
    _ = capsys.readouterr()
    assert out_json.read_text(encoding="utf-8") == json_text_1
    assert out_md.read_text(encoding="utf-8") == md_text_1

    # Filtro --sector funciona deterministamente.
    rc_sec = sector_heatmap_main(
        [
            "--market-db",
            str(market_db),
            "--rubros",
            str(RUBROS_YAML),
            "--policy",
            str(POLICY_YAML),
            "--as-of",
            ds["as_of"],
            "--sector",
            "energia",
            "--format",
            "markdown",
        ]
    )
    assert rc_sec == 0
    md_sec = capsys.readouterr().out
    assert "`energia`" in md_sec
    assert "`renta_variable_global`" not in md_sec

    # Compatible directamente como deterministic_data para hybrid_review.
    hybrid_payload = hybrid_review._collect_deterministic_payload(
        topic="Evaluación sector energía",
        sector="energia",
        simulation_id=None,
        journal_db=None,
        deterministic_data=payload,
    )
    assert hybrid_payload["metrics"]["as_of"] == ds["as_of"]
    assert math.isclose(
        hybrid_payload["metrics"]["correlations"]["90d"]["energia"]["DCOILWTICO"],
        1.0,
        abs_tol=1e-5,
    )

    # También funciona build_sector_heatmap_payload directamente con catálogos reales.
    direct = build_sector_heatmap_payload(
        pd.DataFrame(ds["prices"]),
        exogenous_df=pd.DataFrame(ds["exogenous"]),
        rubros_catalog=load_sector_catalog(RUBROS_YAML),
        policy_config=_load_policy_readonly(POLICY_YAML),
        as_of=ds["as_of"],
    )
    assert render_heatmap_json(direct)
    assert render_heatmap_markdown(direct)
    assert render_heatmap_cli_table(direct)
