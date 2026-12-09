"""Pruebas 100% offline para la capa multi-proveedor (Bloque 4) y data_health.py."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
import yaml

from src.data.providers import (
    check_cross_source_divergence,
    fetch_bcrp_fx,
    fetch_stooq_fx,
    fetch_stooq_prices,
    fetch_with_fallback_and_validate,
    load_markets_config,
    normalize_currency_and_scale,
    parse_bcrp_json,
    parse_stooq_csv,
    parse_stooq_fx_csv,
)
from src.db.schema import connect_sqlite, init_market_db
from src.jobs import data_health
from src.jobs.sync_market import upsert_prices
from src.jobs.sync_market_multi import sync_market_multi


def _load_yaml(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def test_mercados_yaml_covers_policy_and_research_universe() -> None:
    mercados = load_markets_config("config/mercados.yaml")
    policy = _load_yaml("config/politica.yaml")
    rubros = _load_yaml("config/rubros.yaml")

    policy_tickers = {str(e["ticker"]).upper() for e in policy["universo_etfs"]}
    research_tickers: set[str] = set()
    for sec in (rubros.get("rubros") or {}).values():
        for t in sec.get("etfs_investigacion") or []:
            research_tickers.add(str(t).upper())

    all_expected = policy_tickers | research_tickers
    assert len(all_expected) == 34

    etf_cfg = {str(k).upper(): v for k, v in (mercados.get("etfs") or {}).items()}
    assert all_expected.issubset(etf_cfg.keys())

    for ticker in all_expected:
        entry = etf_cfg[ticker]
        assert entry.get("currency") == "USD"
        assert float(entry.get("scale", 0.0)) > 0
        assert len(entry.get("sources") or []) >= 2

    fx_cfg = mercados.get("fx") or {}
    assert "PEN/USD" in fx_cfg
    assert "EUR/USD" in fx_cfg
    assert any(s.get("provider") == "bcrp" for s in fx_cfg["PEN/USD"]["sources"])


def test_parse_stooq_csv_prices_and_fx_inversion() -> None:
    price_csv = (
        "Date,Open,High,Low,Close,Volume\n"
        "2026-12-07,130.0,132.0,129.5,131.25,1200\n"
        "2026-12-08,131.5,133.0,131.0,132.50,1500\n"
    )
    rows = parse_stooq_csv(price_csv, ticker="vwra", currency="USD", scale=1.0)
    assert len(rows) == 2
    assert rows[0]["ticker"] == "VWRA"
    assert rows[1]["close"] == pytest.approx(132.50)
    assert rows[1]["source"] == "stooq"

    fetched = fetch_stooq_prices(
        "vwra.uk",
        ticker="VWRA",
        http_get=lambda _url: price_csv,
    )
    assert len(fetched) == 2

    fx_csv = (
        "Date,Open,High,Low,Close\n"
        "2026-12-07,3.45,3.46,3.44,3.45\n"
        "2026-12-08,3.46,3.47,3.45,3.46\n"
    )
    fx_rows = parse_stooq_fx_csv(fx_csv, base_currency="PEN", quote_currency="USD", invert=True)
    assert len(fx_rows) == 2
    assert fx_rows[0]["rate"] == pytest.approx(1.0 / 3.45)
    assert fx_rows[1]["base_currency"] == "PEN"
    assert fx_rows[1]["quote_currency"] == "USD"

    fetched_fx = fetch_stooq_fx(
        "usdpen",
        base_currency="PEN",
        quote_currency="USD",
        invert=True,
        http_get=lambda _url: fx_csv,
    )
    assert len(fetched_fx) == 2


def test_parse_bcrp_json_handles_spanish_dates_nd_and_inversion() -> None:
    payload = {
        "periods": [
            {"name": "05.Dic.26", "values": ["3.450"]},
            {"name": "06.Dic.26", "values": ["n.d."]},
            {"name": "08.Dic.26", "values": ["3.460"]},
            {"name": "09.Set.26", "values": ["3.500"]},
        ]
    }
    rows = parse_bcrp_json(payload, base_currency="PEN", quote_currency="USD", invert=True)
    assert [r["date"] for r in rows] == ["2026-12-05", "2026-12-08", "2026-09-09"]
    assert rows[0]["rate"] == pytest.approx(1.0 / 3.450)
    assert rows[1]["rate"] == pytest.approx(1.0 / 3.460)
    assert rows[0]["source"] == "bcrp"

    via_fetch = fetch_bcrp_fx(
        "PD04637PD",
        start_date="2026-12-01",
        end_date="2026-12-09",
        http_get=lambda _url: '{"periods":[{"name":"08.Dic.26","values":["3.46"]}]}',
    )
    assert len(via_fetch) == 1
    assert via_fetch[0]["rate"] == pytest.approx(1.0 / 3.46)


def test_normalize_gbp_pence_to_gbp_pounds() -> None:
    raw = [{"ticker": "IGLN", "date": "2026-12-08", "open": 4500.0, "high": 4550.0, "low": 4480.0, "close": 4520.0, "adj_close": 4520.0}]
    norm = normalize_currency_and_scale(raw, expected_currency="GBP", reported_currency="GBp")
    assert norm[0]["currency"] == "GBP"
    assert norm[0]["close"] == pytest.approx(45.20)
    assert norm[0]["open"] == pytest.approx(45.00)


def test_cross_source_divergence_and_fallback_prevent_overwrite(tmp_path: Path) -> None:
    db_path = init_market_db(tmp_path / "market.db")
    upsert_prices(
        db_path,
        [{"ticker": "VWRA", "date": "2026-12-08", "close": 130.0, "source": "seed"}],
    )

    # 1. Caso divergente > 2%: no debe sobrescribir la fila existente en market.db.
    def _divergent_price_fetcher(ticker: str, cfg: dict, src: dict, period: str) -> list[dict]:
        prov = src["provider"]
        val = 130.0 if prov == "yfinance" else 140.0  # 7.14% > 2%
        return [{"ticker": ticker, "date": "2026-12-08", "close": val, "source": prov}]

    def _ok_fx_fetcher(base: str, quote: str, src: dict, period: str) -> list[dict]:
        if src["provider"] == "bcrp":
            raise RuntimeError("BCRP temporalmente no disponible")
        return [{"base_currency": base, "quote_currency": quote, "date": "2026-12-08", "rate": 0.289, "source": src["provider"]}]

    stats = sync_market_multi(
        db_path=db_path,
        tickers=["VWRA"],
        fx_pairs=[("PEN", "USD")],
        price_source_fetcher=_divergent_price_fetcher,
        fx_source_fetcher=_ok_fx_fetcher,
    )
    assert "VWRA" in stats["divergent_skipped"]
    assert stats["prices_inserted"] == 0
    assert stats["prices_updated"] == 0
    assert stats["fx_inserted"] == 1
    assert stats["sources_used"]["PEN/USD"] == "yfinance"

    with connect_sqlite(db_path, read_only=True) as conn:
        row = conn.execute(
            "SELECT close, source FROM prices_daily WHERE ticker='VWRA' AND date='2026-12-08'"
        ).fetchone()
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    assert float(row["close"]) == pytest.approx(130.0)
    assert row["source"] == "seed"
    assert str(mode).lower() == "delete"

    # 2. Caso convergente (<= 2%) en validación directa de helper.
    check = check_cross_source_divergence(
        [{"date": "2026-12-08", "close": 130.0, "source": "yfinance"}],
        [{"date": "2026-12-08", "close": 131.0, "source": "stooq"}],
        threshold_pct=0.02,
    )
    assert check["divergent"] is False

    res = fetch_with_fallback_and_validate(
        [{"provider": "primary"}, {"provider": "secondary"}],
        lambda src: (
            [{"date": "2026-12-08", "close": 130.0, "source": "primary"}]
            if src["provider"] == "primary"
            else [{"date": "2026-12-08", "close": 131.0, "source": "secondary"}]
        ),
        cross_validate=True,
    )
    assert res["skipped_divergence"] is False
    assert res["selected_source"] == "primary"
    assert len(res["rows"]) == 1


def test_data_health_exit_codes(tmp_path: Path) -> None:
    db_path = init_market_db(tmp_path / "market.db")
    policy = _load_yaml("config/politica.yaml")
    tickers = [str(e["ticker"]).upper() for e in policy["universo_etfs"]]

    # Poblar todos los 12 ETFs + PEN/USD frescos en 2026-12-08.
    price_rows = [
        {"ticker": t, "date": "2026-12-08", "close": 100.0, "source": "yfinance"}
        for t in tickers
    ]
    upsert_prices(db_path, price_rows)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "INSERT INTO fx_rates (base_currency, quote_currency, date, rate, source) VALUES ('PEN', 'USD', '2026-12-08', 0.289, 'bcrp')"
        )
        conn.commit()

    rc_ok = data_health.main(
        ["--market-db", str(db_path), "--as-of", "2026-12-10", "--format", "json"]
    )
    assert rc_ok == 0

    # Escenario vencido (> max_antiguedad_dias=5): as_of = 2026-12-20 -> 12 días -> exit 2.
    rc_stale = data_health.main(
        ["--market-db", str(db_path), "--as-of", "2026-12-20", "--format", "table"]
    )
    assert rc_stale == 2

    # Escenario con ticker faltante incluso en fecha reciente -> exit 2.
    with sqlite3.connect(db_path) as conn:
        conn.execute("DELETE FROM prices_daily WHERE ticker = 'IGLN'")
        conn.commit()
    rep_missing = data_health.check_data_health(market_db=db_path, as_of="2026-12-09")
    assert rep_missing["healthy"] is False
    assert "ticker:IGLN:MISSING" in rep_missing["stale_or_missing"]
