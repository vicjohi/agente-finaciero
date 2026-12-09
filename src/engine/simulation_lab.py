"""Laboratorio de simulación en PEN, evaluación post-mortem y memoria en RAG."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import yaml

from dotenv import load_dotenv

from src.agent import llm
from src.db.journal import (
    create_simulation_review,
    create_simulated_portfolio,
    get_simulated_portfolio,
    get_simulation_reviews,
    update_simulated_portfolio_status,
)
from src.db.rag import TextEmbedder, index_text_document
from src.db.schema import connect_sqlite, resolve_market_db_path
from src.db.timescale import load_analytics_frames_from_sqlite, load_sector_catalog
from src.engine.crowd_metrics import is_finite_number, parse_iso_date
from src.engine.optimizer import compute_portfolio_metrics, load_price_matrix
from src.engine.sector_heatmap import (
    EXOGENOUS_SERIES_SPECS,
    _apply_exogenous_transform,
    _extract_ticker_sector_from_catalog,
    _prepare_clean_prices_for_returns,
)
from src.engine.simulator import (
    WalkForwardResult,
    _load_fx_pen_usd_series,
    _resolve_benchmark_weights,
    run_walk_forward_backtest,
    to_base_prices,
)
from src.engine.validator import load_policy

DEFAULT_POLICY_PATH = Path("config/politica.yaml")
DEFAULT_POLICY_MD_PATH = Path("config/politica_inversion.md")

# Priors deterministas anualizados usados únicamente cuando no hay >= 2 días previos a start_date.
_PRIOR_STATS_BY_CATEGORY: dict[str, tuple[float, float]] = {
    "renta_variable_global": (0.08, 0.16),
    "renta_variable_desarrollados": (0.08, 0.16),
    "renta_variable_eeuu": (0.085, 0.17),
    "renta_variable_emergentes": (0.085, 0.20),
    "renta_variable_ex_eeuu": (0.075, 0.16),
    "renta_fija_global": (0.04, 0.06),
    "renta_fija_corto_plazo": (0.038, 0.025),
    "tbills_liquidez": (0.04, 0.01),
    "renta_fija_larga_duracion": (0.045, 0.14),
    "credito_corporativo": (0.05, 0.08),
    "sector_tecnologia": (0.10, 0.22),
    "oro_fisico": (0.045, 0.15),
}


@dataclass(frozen=True)
class SimulatedPortfolio:
    """Cartera simulada en PEN y USD registrada en journal.db."""

    id: int
    created_at: str
    capital_pen: float
    fx_rate: float
    capital_usd: float
    start_date: str
    allocations: list[dict[str, Any]]
    expected_return: float
    expected_volatility: float
    thesis_text: str
    status: str


@dataclass(frozen=True)
class SimulationReviewResult:
    """Resultado de evaluación post-mortem indexado también como lección en RAG."""

    review_id: int
    simulation_id: int
    evaluated_at: str
    start_date: str
    end_date: str
    predicted_return: float
    actual_return: float
    return_diff: float
    actual_value_usd: float
    actual_value_pen: float
    actual_return_pen: float
    fx_return_on_pen: float
    attribution: dict[str, Any]
    analysis_markdown: str
    rag_stats: dict[str, int]


def _resolve_target_weights(
    policy: dict[str, Any],
    market_db_path: Path,
    explicit_weights: dict[str, float] | None = None,
) -> dict[str, float]:
    if explicit_weights:
        clean = {str(k).upper(): float(v) for k, v in explicit_weights.items() if float(v) > 0}
        total = sum(clean.values())
        if total <= 0:
            raise ValueError("target_weights debe tener al menos un peso positivo.")
        return {k: v / total for k, v in clean.items()}

    with connect_sqlite(market_db_path, read_only=True) as conn:
        available = {
            str(r["ticker"]).upper()
            for r in conn.execute("SELECT DISTINCT ticker FROM prices_daily").fetchall()
        }

    if not available:
        raise ValueError(f"No hay precios históricos en '{market_db_path}'. Ejecuta sync_market primero.")

    bench = policy.get("benchmark_retorno") or {}
    mapped: dict[str, float] = {}
    for raw_key, raw_w in bench.items():
        key = str(raw_key).upper()
        w = float(raw_w)
        if key in available:
            mapped[key] = mapped.get(key, 0.0) + w
        elif key == "BONOS_GLOBAL":
            for proxy in ("AGGU", "IBTA", "IB01"):
                if proxy in available:
                    mapped[proxy] = mapped.get(proxy, 0.0) + w
                    break

    total = sum(mapped.values())
    if total <= 0:
        raise ValueError("Ningún ticker de benchmark_retorno tiene precios disponibles en market.db.")
    return {k: v / total for k, v in mapped.items()}


def _resolve_common_date(
    market_db_path: Path,
    tickers: list[str],
    *,
    pick: str,  # "min" o "max"
) -> str:
    placeholders = ",".join("?" for _ in tickers)
    with connect_sqlite(market_db_path, read_only=True) as conn:
        rows = conn.execute(
            f"""
            SELECT MIN(date) AS min_d, MAX(date) AS max_d
            FROM prices_daily
            WHERE ticker IN ({placeholders})
            GROUP BY ticker
            """,
            tickers,
        ).fetchall()

    if len(rows) < len(tickers):
        raise ValueError("Faltan series de precios en market.db para alguno de los tickers objetivo.")

    if pick == "min":
        return max(str(r["min_d"])[:10] for r in rows)
    return min(str(r["max_d"])[:10] for r in rows)


def _get_prices_on_or_before(
    market_db_path: Path,
    tickers: list[str],
    target_date: str,
) -> dict[str, tuple[float, str]]:
    result: dict[str, tuple[float, str]] = {}
    with connect_sqlite(market_db_path, read_only=True) as conn:
        for ticker in tickers:
            row = conn.execute(
                """
                SELECT date, COALESCE(adj_close, close) AS px
                FROM prices_daily
                WHERE ticker = ? AND date <= ?
                ORDER BY date DESC
                LIMIT 1
                """,
                (ticker, target_date),
            ).fetchone()
            if row is None:
                raise ValueError(
                    f"No existe precio para {ticker} en o antes de '{target_date}' en market.db."
                )
            result[ticker] = (float(row["px"]), str(row["date"])[:10])
    return result


def _get_fx_pen_usd(market_db_path: Path, target_date: str) -> tuple[float, str]:
    """Obtiene el tipo de cambio PEN -> USD en o antes de target_date desde market.db (:ro)."""
    with connect_sqlite(market_db_path, read_only=True) as conn:
        for order_clause, cmp_op in (("date <= ?", "DESC"), ("1=1", "ASC")):
            row = conn.execute(
                f"""
                SELECT date, rate
                FROM fx_rates
                WHERE base_currency = 'PEN' AND quote_currency = 'USD' AND {order_clause}
                ORDER BY date {cmp_op}
                LIMIT 1
                """,
                (target_date,) if order_clause != "1=1" else (),
            ).fetchone()
            if row is not None and float(row["rate"]) > 0:
                return float(row["rate"]), str(row["date"])[:10]

            inv = conn.execute(
                f"""
                SELECT date, rate
                FROM fx_rates
                WHERE base_currency = 'USD' AND quote_currency = 'PEN' AND {order_clause}
                ORDER BY date {cmp_op}
                LIMIT 1
                """,
                (target_date,) if order_clause != "1=1" else (),
            ).fetchone()
            if inv is not None and float(inv["rate"]) > 0:
                return 1.0 / float(inv["rate"]), str(inv["date"])[:10]

    raise ValueError(
        "No hay tipo de cambio PEN/USD en market.db (fx_rates). Ejecuta sync_market primero."
    )


def _estimate_expected_stats(
    market_db_path: Path,
    target_weights: dict[str, float],
    start_date: str,
    policy: dict[str, Any],
) -> tuple[float, float]:
    """Estima retorno y volatilidad anual esperada usando únicamente datos <= start_date."""
    tickers = sorted(target_weights.keys())
    hist = load_price_matrix(market_db_path, tickers=tickers, end_date=start_date)
    if not hist.empty and len(hist) >= 2:
        metrics = compute_portfolio_metrics(hist, target_weights)
        return float(metrics.expected_annual_return), float(metrics.annual_volatility)

    # Prior determinista por categoría cuando solo existe la fecha inicial (sin mirar futuro).
    cat_by_ticker = {
        str(etf["ticker"]).upper(): str(etf.get("categoria", "renta_variable_global"))
        for etf in policy.get("universo_etfs", [])
    }
    exp_ret = 0.0
    var_sum = 0.0
    for ticker, weight in target_weights.items():
        cat = cat_by_ticker.get(ticker, "renta_variable_global")
        r_prior, v_prior = _PRIOR_STATS_BY_CATEGORY.get(cat, (0.07, 0.14))
        exp_ret += weight * r_prior
        var_sum += (weight * v_prior) ** 2
    return round(exp_ret, 6), round(math.sqrt(var_sum), 6)


def create_pen_simulation(
    capital_pen: float = 1000.0,
    start_date: str | None = None,
    *,
    market_db: str | Path | None = None,
    journal_db: str | Path | None = None,
    policy_path: str | Path | None = None,
    target_weights: dict[str, float] | None = None,
    fee_pct: float = 0.001,
    fx_spread_pct: float = 0.0,
    thesis_text: str = "",
) -> SimulatedPortfolio:
    """Crea una simulación de cartera desde PEN hacia USD usando market.db en :ro."""
    load_dotenv()

    if capital_pen <= 0:
        raise ValueError("capital_pen debe ser mayor que cero.")
    if fx_spread_pct < 0 or fx_spread_pct >= 0.5:
        raise ValueError("fx_spread_pct debe estar en [0.0, 0.5).")

    resolved_policy_path = Path(policy_path or DEFAULT_POLICY_PATH)
    policy = load_policy(resolved_policy_path)
    max_fee = float(policy.get("costo_operacion_max_pct", 0.005))
    include_fx = bool(policy.get("costo_operacion_incluye_fx", False))
    effective_entry_cost = float(fee_pct) + (float(fx_spread_pct) if include_fx else 0.0)
    if fee_pct < 0 or effective_entry_cost > max_fee + 1e-12:
        raise ValueError(
            f"costo de entrada ({effective_entry_cost:.4%}) fuera del límite permitido en política ({max_fee:.4%})."
        )

    resolved_market = resolve_market_db_path(market_db)
    if not resolved_market.is_file():
        raise FileNotFoundError(f"No existe market.db en '{resolved_market}'.")

    weights = _resolve_target_weights(policy, resolved_market, target_weights)
    tickers = sorted(weights.keys())
    resolved_start = (
        str(start_date)[:10]
        if start_date
        else _resolve_common_date(resolved_market, tickers, pick="min")
    )

    entry_prices = _get_prices_on_or_before(resolved_market, tickers, resolved_start)
    fx_rate, fx_date = _get_fx_pen_usd(resolved_market, resolved_start)
    effective_fx_rate = fx_rate * (1.0 - float(fx_spread_pct))
    capital_usd = round(float(capital_pen) * effective_fx_rate, 4)

    etf_meta = {
        str(etf["ticker"]).upper(): etf for etf in policy.get("universo_etfs", [])
    }

    allocations: list[dict[str, Any]] = []
    for ticker in tickers:
        w = weights[ticker]
        entry_px, px_date = entry_prices[ticker]
        gross_usd = capital_usd * w
        fee_usd = gross_usd * fee_pct
        net_usd = gross_usd - fee_usd
        shares = net_usd / entry_px if entry_px > 0 else 0.0
        meta = etf_meta.get(ticker, {})
        alloc_item: dict[str, Any] = {
            "ticker": ticker,
            "bloque": str(meta.get("bloque", "nucleo")),
            "weight": round(w, 6),
            "entry_price": round(entry_px, 6),
            "price_date": px_date,
            "amount_usd_gross": round(gross_usd, 4),
            "fee_usd": round(fee_usd, 4),
            "amount_usd_net": round(net_usd, 4),
            "shares": round(shares, 8),
        }
        if fx_spread_pct > 0:
            alloc_item["fx_spread_pct"] = round(float(fx_spread_pct), 6)
        allocations.append(alloc_item)

    exp_ret, exp_vol = _estimate_expected_stats(
        resolved_market, weights, resolved_start, policy
    )
    spread_note = f", spread FX {fx_spread_pct:.2%}" if fx_spread_pct > 0 else ""
    resolved_thesis = thesis_text.strip() or (
        f"Simulación inicial en PEN ({capital_pen:.2f} PEN @ {fx_rate:.4f} PEN/USD, "
        f"FX {fx_date}) asignada según política vigente con comisión {fee_pct:.2%}{spread_note}."
    )

    sim_id = create_simulated_portfolio(
        journal_db,
        capital_pen=round(float(capital_pen), 4),
        fx_rate=round(fx_rate, 6),
        capital_usd=capital_usd,
        start_date=resolved_start,
        allocations=allocations,
        expected_return=exp_ret,
        expected_volatility=exp_vol,
        thesis_text=resolved_thesis,
        status="open",
    )
    saved = get_simulated_portfolio(journal_db, sim_id)
    assert saved is not None
    return SimulatedPortfolio(**saved)


def _build_postmortem_system_prompt(policy_md_path: str | Path | None = None) -> str:
    md_path = Path(policy_md_path or DEFAULT_POLICY_MD_PATH)
    policy_text = (
        md_path.read_text(encoding="utf-8")
        if md_path.is_file()
        else "Política de inversión no disponible."
    )
    return (
        "Eres un analista cuantitativo revisando un post-mortem de simulación.\n"
        "REGLAS ESTRICTAS:\n"
        "1. Python calcula, tú explicas: usa únicamente las cifras exactas del bloque "
        "POSTMORTEM_DATA; nunca inventes ni recalcules retornos ni tipos de cambio.\n"
        "2. Explica de forma concisa por qué la cartera acertó o divergió de lo esperado, "
        "separando el desempeño de los ETFs en USD del efecto cambiario PEN/USD.\n"
        "3. Cierra con 2 lecciones accionables para futuras asignaciones.\n\n"
        f"{policy_text}"
    )


def evaluate_simulation(
    simulation_id: int,
    end_date: str | None = None,
    *,
    market_db: str | Path | None = None,
    journal_db: str | Path | None = None,
    lancedb_path: str | Path | None = None,
    policy_path: str | Path | None = None,
    policy_md_path: str | Path | None = None,
    fx_spread_pct: float = 0.0,
    pen_cash_yield_anual: float = 0.0,
    light: bool = False,
    embedder: TextEmbedder | None = None,
    llm_client: Any = None,
) -> SimulationReviewResult:
    """Evalúa una simulación contra precios reales en market.db (:ro) e indexa lección en RAG."""
    load_dotenv()

    if fx_spread_pct < 0 or fx_spread_pct >= 0.5:
        raise ValueError("fx_spread_pct debe estar en [0.0, 0.5).")
    if pen_cash_yield_anual < 0:
        raise ValueError("pen_cash_yield_anual no puede ser negativo.")

    sim = get_simulated_portfolio(journal_db, simulation_id)
    if sim is None:
        raise ValueError(f"No existe simulación con id={simulation_id} en journal.db.")

    resolved_market = resolve_market_db_path(market_db)
    if not resolved_market.is_file():
        raise FileNotFoundError(f"No existe market.db en '{resolved_market}'.")

    allocations: list[dict[str, Any]] = list(sim["allocations"])
    tickers = [str(item["ticker"]).upper() for item in allocations]
    resolved_end = (
        str(end_date)[:10]
        if end_date
        else _resolve_common_date(resolved_market, tickers, pick="max")
    )

    end_prices = _get_prices_on_or_before(resolved_market, tickers, resolved_end)
    end_fx_rate, end_fx_date = _get_fx_pen_usd(resolved_market, resolved_end)

    start_dt = datetime.strptime(sim["start_date"], "%Y-%m-%d")
    end_dt = datetime.strptime(resolved_end, "%Y-%m-%d")
    horizon_days = (end_dt - start_dt).days

    if horizon_days > 0 and (1.0 + sim["expected_return"]) > 0:
        predicted_return = (1.0 + sim["expected_return"]) ** (horizon_days / 365.25) - 1.0
    else:
        predicted_return = 0.0

    capital_usd = float(sim["capital_usd"])
    capital_pen = float(sim["capital_pen"])
    start_fx_rate = float(sim["fx_rate"])

    actual_value_usd = 0.0
    etf_attribution: list[dict[str, Any]] = []
    for item in allocations:
        ticker = str(item["ticker"]).upper()
        shares = float(item["shares"])
        gross_usd = float(item["amount_usd_gross"])
        entry_px = float(item["entry_price"])
        end_px, end_px_date = end_prices[ticker]
        end_val_usd = shares * end_px
        actual_value_usd += end_val_usd

        pnl_usd = end_val_usd - gross_usd
        etf_ret = (pnl_usd / gross_usd) if gross_usd > 0 else 0.0
        contrib = (pnl_usd / capital_usd) if capital_usd > 0 else 0.0
        etf_attribution.append(
            {
                "ticker": ticker,
                "bloque": item.get("bloque", "nucleo"),
                "weight": float(item["weight"]),
                "entry_price": round(entry_px, 6),
                "end_price": round(end_px, 6),
                "end_price_date": end_px_date,
                "amount_usd_gross": round(gross_usd, 4),
                "end_value_usd": round(end_val_usd, 4),
                "pnl_usd": round(pnl_usd, 4),
                "return_usd": round(etf_ret, 6),
                "contribution_to_return_usd": round(contrib, 6),
            }
        )

    actual_value_pen = (actual_value_usd / end_fx_rate) * (1.0 - float(fx_spread_pct))
    actual_return = (actual_value_usd - capital_usd) / capital_usd if capital_usd > 0 else 0.0
    actual_return_pen = (actual_value_pen - capital_pen) / capital_pen if capital_pen > 0 else 0.0
    fx_return_on_pen = (start_fx_rate / end_fx_rate) - 1.0 if end_fx_rate > 0 else 0.0
    return_diff = actual_return - predicted_return

    # Comparativa contra benchmark_retorno de la política y contra "no hacer nada" (PEN sin invertir).
    resolved_policy_path = Path(policy_path or DEFAULT_POLICY_PATH)
    benchmark_return_usd: float | None = None
    excess_vs_benchmark_usd: float | None = None
    benchmark_return_pen: float | None = None
    excess_vs_benchmark_pen: float | None = None
    if resolved_policy_path.is_file():
        try:
            policy_cfg = load_policy(resolved_policy_path)
            bench_weights = _resolve_target_weights(policy_cfg, resolved_market)
            bench_tickers = sorted(bench_weights.keys())
            bench_start_px = _get_prices_on_or_before(resolved_market, bench_tickers, sim["start_date"])
            bench_end_px = _get_prices_on_or_before(resolved_market, bench_tickers, resolved_end)
            bench_ret = 0.0
            for bt, bw in bench_weights.items():
                s_px = bench_start_px[bt][0]
                e_px = bench_end_px[bt][0]
                if s_px > 0:
                    bench_ret += bw * ((e_px / s_px) - 1.0)
            benchmark_return_usd = round(bench_ret, 6)
            excess_vs_benchmark_usd = round(actual_return - benchmark_return_usd, 6)
            benchmark_return_pen = round(
                ((1.0 + benchmark_return_usd) * (1.0 + fx_return_on_pen)) - 1.0,
                6,
            )
            excess_vs_benchmark_pen = round(actual_return_pen - benchmark_return_pen, 6)
        except Exception:
            benchmark_return_usd = None
            excess_vs_benchmark_usd = None
            benchmark_return_pen = None
            excess_vs_benchmark_pen = None

    if horizon_days > 0 and pen_cash_yield_anual > 0:
        do_nothing_return_pen = round(
            ((1.0 + float(pen_cash_yield_anual)) ** (horizon_days / 365.25)) - 1.0,
            6,
        )
    else:
        do_nothing_return_pen = 0.0
    excess_vs_do_nothing_pen = round(actual_return_pen - do_nothing_return_pen, 6)
    excess_vs_usd_cash_pen = round(actual_return_pen - fx_return_on_pen, 6)

    attribution = {
        "start_date": sim["start_date"],
        "end_date": resolved_end,
        "horizon_days": horizon_days,
        "start_fx_pen_usd": round(start_fx_rate, 6),
        "end_fx_pen_usd": round(end_fx_rate, 6),
        "end_fx_date": end_fx_date,
        "fx_spread_pct": round(float(fx_spread_pct), 6),
        "pen_cash_yield_anual": round(float(pen_cash_yield_anual), 6),
        "fx_return_on_pen": round(fx_return_on_pen, 6),
        "actual_return_usd": round(actual_return, 6),
        "actual_return_pen": round(actual_return_pen, 6),
        "predicted_return_usd": round(predicted_return, 6),
        "return_diff_usd": round(return_diff, 6),
        "benchmark_return_usd": benchmark_return_usd,
        "excess_vs_benchmark_usd": excess_vs_benchmark_usd,
        "benchmark_return_pen": benchmark_return_pen,
        "excess_vs_benchmark_pen": excess_vs_benchmark_pen,
        "do_nothing_return_pen": do_nothing_return_pen,
        "excess_vs_do_nothing_pen": excess_vs_do_nothing_pen,
        "excess_vs_usd_cash_pen": excess_vs_usd_cash_pen,
        "etfs": etf_attribution,
    }

    prompt = (
        "Redacta el análisis post-mortem en español de esta simulación usando solo las "
        "cifras deterministas adjuntas.\n\n"
        "POSTMORTEM_DATA:\n"
        f"{json.dumps({'simulation_id': simulation_id, 'thesis': sim['thesis_text'], 'attribution': attribution}, ensure_ascii=False, indent=2)}"
    )
    llm_narrative = llm.ask(
        prompt,
        system_prompt=_build_postmortem_system_prompt(policy_md_path),
        light=light,
        purpose="simulation_postmortem",
        db_path=journal_db,
        client=llm_client,
    )

    etf_lines = "\n".join(
        f"- **{e['ticker']}** ({e['bloque']}): entrada `{e['entry_price']:.4f}` → cierre "
        f"`{e['end_price']:.4f}` | retorno USD `{e['return_usd']:.2%}` | "
        f"contribución `{e['contribution_to_return_usd']:.2%}`"
        for e in etf_attribution
    )
    bench_line = (
        f"- **Benchmark pasivo USD:** {benchmark_return_usd:.2%} "
        f"(exceso `{excess_vs_benchmark_usd:+.2%}`)\n"
        if benchmark_return_usd is not None and excess_vs_benchmark_usd is not None
        else ""
    )
    analysis_markdown = (
        f"# Lección Aprendida — Simulación #{simulation_id} ({sim['start_date']} → {resolved_end})\n\n"
        f"- **Capital inicial:** {capital_pen:.2f} PEN (`{capital_usd:.2f} USD` @ FX `{start_fx_rate:.4f}`)\n"
        f"- **Valor final:** {actual_value_usd:.2f} USD / {actual_value_pen:.2f} PEN (@ FX `{end_fx_rate:.4f}`)\n"
        f"- **Retorno esperado (periodo {horizon_days}d):** {predicted_return:.2%}\n"
        f"- **Retorno real USD:** {actual_return:.2%} (diferencia `{return_diff:+.2%}`)\n"
        f"{bench_line}"
        f"- **Retorno real PEN:** {actual_return_pen:.2%} (impacto FX PEN/USD `{fx_return_on_pen:+.2%}` | "
        f"vs. no hacer nada PEN `{excess_vs_do_nothing_pen:+.2%}` | vs. solo caja USD `{excess_vs_usd_cash_pen:+.2%}`)\n\n"
        "## Atribución por ETF\n"
        f"{etf_lines}\n\n"
        "## Análisis Post-Mortem\n"
        f"{llm_narrative.strip()}\n"
    )

    review_id = create_simulation_review(
        journal_db,
        simulation_id=simulation_id,
        end_date=resolved_end,
        predicted_return=round(predicted_return, 6),
        actual_return=round(actual_return, 6),
        return_diff=round(return_diff, 6),
        actual_value_usd=round(actual_value_usd, 4),
        actual_value_pen=round(actual_value_pen, 4),
        attribution=attribution,
        analysis_markdown=analysis_markdown,
    )
    update_simulated_portfolio_status(journal_db, simulation_id, "evaluated")

    rag_stats = index_text_document(
        analysis_markdown,
        source=f"simulation_review:{simulation_id}:{resolved_end}",
        filename=f"leccion_simulacion_{simulation_id}.md",
        category="leccion_aprendida",
        doc_date=resolved_end,
        lancedb_path=lancedb_path,
        embedder=embedder,
    )

    reviews = get_simulation_reviews(journal_db, simulation_id=simulation_id, limit=1)
    saved_ts = reviews[0]["evaluated_at"] if reviews else resolved_end
    return SimulationReviewResult(
        review_id=review_id,
        simulation_id=simulation_id,
        evaluated_at=saved_ts,
        start_date=sim["start_date"],
        end_date=resolved_end,
        predicted_return=round(predicted_return, 6),
        actual_return=round(actual_return, 6),
        return_diff=round(return_diff, 6),
        actual_value_usd=round(actual_value_usd, 4),
        actual_value_pen=round(actual_value_pen, 4),
        actual_return_pen=round(actual_return_pen, 6),
        fx_return_on_pen=round(fx_return_on_pen, 6),
        attribution=attribution,
        analysis_markdown=analysis_markdown,
        rag_stats=rag_stats,
    )


DEFAULT_TOURNAMENT_STRATEGIES: tuple[str, ...] = (
    "momentum_relativo",
    "hrp",
    "black_litterman",
    "vol_vix_regime",
)
DEFAULT_RUBROS_PATH = Path("config/rubros.yaml")


@dataclass(frozen=True)
class TournamentEntry:
    """Fila rankeada de una estrategia o baseline en el torneo walk-forward."""

    overall_rank: int
    strategy_name: str
    is_baseline: bool
    mode: str
    core_protected: bool
    n_folds: int
    n_oos_bars: int
    start_date: str
    end_date: str
    initial_cash: float
    final_value: float
    total_return: float
    cagr: float
    max_drawdown: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    excess_vs_benchmark: float
    excess_vs_do_nothing: float
    total_fees_paid: float
    orders_count: int
    policy_compliant: bool
    rank_calmar: int
    rank_sortino: int
    rank_mdd: int
    rank_excess_benchmark: int
    rank_excess_do_nothing: int
    composite_rank_score: float
    latest_weights: dict[str, float]
    folds: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class TournamentReport:
    """Reporte completo determinista del torneo comparativo multi-rubro."""

    schema_version: int
    mode: str
    scope: str
    core_protected: bool
    start_date: str
    end_date: str
    n_folds: int
    n_oos_bars: int
    train_window: int
    test_window: int
    fees: float
    slippage: float
    core_weights: dict[str, float]
    satellite_tickers: tuple[str, ...]
    defensive_ticker: str | None
    winner_strategy: str
    winner_active_strategy: str | None
    decision_protocol_note: str
    entries: tuple[TournamentEntry, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "mode": self.mode,
            "scope": self.scope,
            "core_protected": self.core_protected,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "n_folds": self.n_folds,
            "n_oos_bars": self.n_oos_bars,
            "train_window": self.train_window,
            "test_window": self.test_window,
            "fees": self.fees,
            "slippage": self.slippage,
            "core_weights": dict(self.core_weights),
            "satellite_tickers": list(self.satellite_tickers),
            "defensive_ticker": self.defensive_ticker,
            "winner_strategy": self.winner_strategy,
            "winner_active_strategy": self.winner_active_strategy,
            "decision_protocol_note": self.decision_protocol_note,
            "entries": [asdict(e) for e in self.entries],
        }


def _resolve_tournament_universe(
    prices: pd.DataFrame,
    policy: dict[str, Any],
    *,
    rubros_path: str | Path | None,
    mode: str,
    core_weights: dict[str, float] | None,
    satellite_tickers: Sequence[str] | None,
    defensive_ticker: str | None,
) -> tuple[dict[str, float], list[str], str | None]:
    cols = [str(c).strip().upper() for c in prices.columns]
    col_set = set(cols)

    resolved_core = core_weights or _resolve_benchmark_weights(policy, cols)
    if not resolved_core:
        nucleo_etfs = [
            str(etf["ticker"]).upper()
            for etf in policy.get("universo_etfs", [])
            if str(etf.get("bloque", "")) == "nucleo" and str(etf["ticker"]).upper() in col_set
        ]
        if not nucleo_etfs:
            raise ValueError("No hay tickers del bloque Núcleo disponibles en prices.")
        w = 1.0 / len(nucleo_etfs)
        resolved_core = {t: w for t in nucleo_etfs}

    resolved_def: str | None = None
    if defensive_ticker and str(defensive_ticker).strip().upper() in col_set:
        resolved_def = str(defensive_ticker).strip().upper()
    else:
        for candidate in ("IB01", "IBTA", "AGGU"):
            if candidate in col_set and candidate not in resolved_core:
                resolved_def = candidate
                break

    if satellite_tickers is not None:
        resolved_sat = [
            str(t).strip().upper()
            for t in satellite_tickers
            if str(t).strip().upper() in col_set
        ]
    elif mode == "core_satellite":
        resolved_sat = [
            str(etf["ticker"]).upper()
            for etf in policy.get("universo_etfs", [])
            if str(etf.get("bloque", "")) == "satelites" and str(etf["ticker"]).upper() in col_set
        ]
    else:
        rubros_file = Path(rubros_path or DEFAULT_RUBROS_PATH)
        rubros_tickers: list[str] = []
        if rubros_file.is_file():
            cat = yaml.safe_load(rubros_file.read_text(encoding="utf-8")) or {}
            for meta in (cat.get("rubros") or {}).values():
                if isinstance(meta, dict):
                    for t in meta.get("etfs_investigacion") or []:
                        tu = str(t).strip().upper()
                        if tu in col_set and tu not in rubros_tickers and tu != resolved_def:
                            rubros_tickers.append(tu)
        resolved_sat = rubros_tickers or [t for t in cols if t != resolved_def]

    if not resolved_sat:
        raise ValueError("No hay tickers satélite/investigación disponibles en prices.")
    return resolved_core, resolved_sat, resolved_def


def _dense_rank(values: list[tuple[str, float]], *, reverse: bool) -> dict[str, int]:
    ordered = sorted(values, key=lambda item: (-item[1] if reverse else item[1], item[0]))
    ranks: dict[str, int] = {}
    prev_val: float | None = None
    current_rank = 0
    for idx, (name, val) in enumerate(ordered, start=1):
        if prev_val is None or abs(val - prev_val) > 1e-9:
            current_rank = idx
            prev_val = val
        ranks[name] = current_rank
    return ranks


def run_strategy_tournament(
    prices: pd.DataFrame,
    *,
    policy: dict[str, Any] | None = None,
    policy_path: str | Path | None = None,
    rubros_path: str | Path | None = None,
    vix_series: pd.Series | None = None,
    core_weights: dict[str, float] | None = None,
    satellite_tickers: Sequence[str] | None = None,
    defensive_ticker: str | None = None,
    strategies: Sequence[str] | None = None,
    mode: str = "core_satellite",
    train_window: int = 126,
    test_window: int = 42,
    step: int | None = None,
    expanding: bool = False,
    initial_cash: float = 10_000.0,
    fees: float = 0.001,
    slippage: float = 0.0005,
    rebalance_freq: str = "M",
    momentum_lookback: int = 60,
    vol_threshold: float = 0.22,
    vix_threshold: float = 25.0,
    views: dict[str, float] | None = None,
) -> TournamentReport:
    """Ejecuta un torneo walk-forward determinista multi-rubro neto de costos."""
    cfg = policy if policy is not None else load_policy(policy_path or DEFAULT_POLICY_PATH)
    max_fee = float(cfg.get("costo_operacion_max_pct", 0.005))
    if fees < 0 or fees > max_fee:
        raise ValueError(
            f"fees ({fees:.4%}) supera costo_operacion_max_pct ({max_fee:.4%}) de politica.yaml."
        )

    norm_mode = mode.strip().lower()
    if norm_mode not in {"core_satellite", "lab_only"}:
        raise ValueError(f"mode inválido: {mode!r}. Use 'core_satellite' o 'lab_only'.")

    resolved_core, resolved_sat, resolved_def = _resolve_tournament_universe(
        prices,
        cfg,
        rubros_path=rubros_path,
        mode=norm_mode,
        core_weights=core_weights,
        satellite_tickers=satellite_tickers,
        defensive_ticker=defensive_ticker,
    )

    active_list = list(strategies or DEFAULT_TOURNAMENT_STRATEGIES)
    all_names: list[str] = []
    for name in [*active_list, "benchmark_politica", "no_hacer_nada"]:
        if name not in all_names:
            all_names.append(name)

    wf_results: dict[str, WalkForwardResult] = {}
    for name in all_names:
        wf_results[name] = run_walk_forward_backtest(
            prices,
            name,
            core_weights=resolved_core,
            satellite_tickers=resolved_sat,
            policy=cfg,
            defensive_ticker=resolved_def,
            vix_series=vix_series,
            mode=norm_mode,
            train_window=train_window,
            test_window=test_window,
            step=step,
            expanding=expanding,
            initial_cash=initial_cash,
            fees=fees,
            slippage=slippage,
            rebalance_freq=rebalance_freq,
            momentum_lookback=momentum_lookback,
            vol_threshold=vol_threshold,
            vix_threshold=vix_threshold,
            views=views,
        )

    bench_ret = wf_results["benchmark_politica"].total_return
    do_nothing_ret = wf_results["no_hacer_nada"].total_return

    calmar_vals = [(n, wf_results[n].calmar_ratio) for n in all_names]
    sortino_vals = [(n, wf_results[n].sortino_ratio) for n in all_names]
    mdd_vals = [(n, abs(wf_results[n].max_drawdown)) for n in all_names]
    ex_bench_vals = [(n, wf_results[n].total_return - bench_ret) for n in all_names]
    ex_nothing_vals = [(n, wf_results[n].total_return - do_nothing_ret) for n in all_names]

    r_calmar = _dense_rank(calmar_vals, reverse=True)
    r_sortino = _dense_rank(sortino_vals, reverse=True)
    r_mdd = _dense_rank(mdd_vals, reverse=False)
    r_ex_bench = _dense_rank(ex_bench_vals, reverse=True)
    r_ex_nothing = _dense_rank(ex_nothing_vals, reverse=True)

    prelim: list[tuple[tuple[float, float, float, str], TournamentEntry]] = []
    for name in all_names:
        wf = wf_results[name]
        ex_b = round(wf.total_return - bench_ret, 6)
        ex_n = round(wf.total_return - do_nothing_ret, 6)
        comp = round(
            (r_calmar[name] + r_sortino[name] + r_mdd[name] + r_ex_bench[name] + r_ex_nothing[name]) / 5.0,
            4,
        )
        entry = TournamentEntry(
            overall_rank=0,
            strategy_name=name,
            is_baseline=name in {"benchmark_politica", "no_hacer_nada"},
            mode=wf.mode,
            core_protected=wf.core_protected,
            n_folds=wf.n_folds,
            n_oos_bars=wf.n_oos_bars,
            start_date=wf.start_date,
            end_date=wf.end_date,
            initial_cash=wf.initial_cash,
            final_value=wf.final_value,
            total_return=wf.total_return,
            cagr=wf.cagr,
            max_drawdown=wf.max_drawdown,
            sharpe_ratio=wf.sharpe_ratio,
            sortino_ratio=wf.sortino_ratio,
            calmar_ratio=wf.calmar_ratio,
            excess_vs_benchmark=ex_b,
            excess_vs_do_nothing=ex_n,
            total_fees_paid=wf.total_fees_paid,
            orders_count=wf.orders_count,
            policy_compliant=wf.policy_compliant,
            rank_calmar=r_calmar[name],
            rank_sortino=r_sortino[name],
            rank_mdd=r_mdd[name],
            rank_excess_benchmark=r_ex_bench[name],
            rank_excess_do_nothing=r_ex_nothing[name],
            composite_rank_score=comp,
            latest_weights=wf.latest_weights,
            folds=tuple(asdict(f) for f in wf.folds),
        )
        sort_key = (comp, -wf.calmar_ratio, -wf.sortino_ratio, name)
        prelim.append((sort_key, entry))

    prelim.sort(key=lambda pair: pair[0])
    ranked_entries: list[TournamentEntry] = []
    for idx, (_, entry) in enumerate(prelim, start=1):
        ranked_entries.append(
            TournamentEntry(
                **{**asdict(entry), "overall_rank": idx}
            )
        )

    first_wf = wf_results[all_names[0]]
    winner = ranked_entries[0].strategy_name
    active_winners = [e.strategy_name for e in ranked_entries if not e.is_baseline]
    scope = (
        "bloque_satelite_protegido"
        if norm_mode == "core_satellite"
        else "laboratorio_no_ejecutable"
    )

    return TournamentReport(
        schema_version=1,
        mode=norm_mode,
        scope=scope,
        core_protected=(norm_mode == "core_satellite"),
        start_date=first_wf.start_date,
        end_date=first_wf.end_date,
        n_folds=first_wf.n_folds,
        n_oos_bars=first_wf.n_oos_bars,
        train_window=int(train_window),
        test_window=int(test_window),
        fees=float(fees),
        slippage=float(slippage),
        core_weights={k: round(v, 6) for k, v in resolved_core.items()},
        satellite_tickers=tuple(resolved_sat),
        defensive_ticker=resolved_def,
        winner_strategy=winner,
        winner_active_strategy=active_winners[0] if active_winners else None,
        decision_protocol_note=(
            "Torneo determinista walk-forward. Ninguna estrategia ejecuta órdenes sin "
            "decision_gate.evaluate(), validator.py, simulación pre-orden y proposal_hash confirmado."
        ),
        entries=tuple(ranked_entries),
    )


def run_strategy_tournament_from_db(
    market_db: str | Path | None = None,
    *,
    policy_path: str | Path | None = None,
    rubros_path: str | Path | None = None,
    as_of: str | None = None,
    mode: str = "core_satellite",
    train_window: int = 126,
    test_window: int = 42,
    step: int | None = None,
    expanding: bool = False,
    initial_cash: float = 10_000.0,
    fees: float = 0.001,
    slippage: float = 0.0005,
    rebalance_freq: str = "M",
    momentum_lookback: int = 60,
    vol_threshold: float = 0.22,
    vix_threshold: float = 25.0,
    denominate: str = "USD",
) -> TournamentReport:
    """Lee precios y VIXCLS de market.db (:ro) y ejecuta el torneo walk-forward."""
    norm_denom = str(denominate or "USD").strip().upper()
    if norm_denom not in {"USD", "PEN"}:
        raise ValueError(f"denominate inválido: {denominate!r}. Use 'USD' o 'PEN'.")

    resolved_market = resolve_market_db_path(market_db)
    if not resolved_market.is_file():
        raise FileNotFoundError(f"No existe market.db en '{resolved_market}'.")

    policy = load_policy(policy_path or DEFAULT_POLICY_PATH)
    prices = load_price_matrix(resolved_market, end_date=as_of)
    if norm_denom == "PEN":
        fx_series = _load_fx_pen_usd_series(resolved_market, end_date=as_of)
        prices = to_base_prices(prices, fx_series)

    vix_series: pd.Series | None = None
    with connect_sqlite(resolved_market, read_only=True) as conn:
        has_exo = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='exogenous_series'"
        ).fetchone()
        if has_exo:
            if as_of:
                vix_rows = conn.execute(
                    """
                    SELECT date, value FROM exogenous_series
                    WHERE series_id = 'VIXCLS' AND date <= ?
                    ORDER BY date ASC
                    """,
                    (str(as_of)[:10],),
                ).fetchall()
            else:
                vix_rows = conn.execute(
                    """
                    SELECT date, value FROM exogenous_series
                    WHERE series_id = 'VIXCLS'
                    ORDER BY date ASC
                    """
                ).fetchall()
            if vix_rows:
                vix_series = pd.Series(
                    [float(r["value"]) for r in vix_rows],
                    index=pd.to_datetime([str(r["date"])[:10] for r in vix_rows]),
                    dtype=float,
                )

    return run_strategy_tournament(
        prices,
        policy=policy,
        rubros_path=rubros_path,
        vix_series=vix_series,
        mode=mode,
        train_window=train_window,
        test_window=test_window,
        step=step,
        expanding=expanding,
        initial_cash=initial_cash,
        fees=fees,
        slippage=slippage,
        rebalance_freq=rebalance_freq,
        momentum_lookback=momentum_lookback,
        vol_threshold=vol_threshold,
        vix_threshold=vix_threshold,
    )


def render_tournament_table(report: TournamentReport) -> str:
    """Renderiza el ranking walk-forward en tabla legible para terminal."""
    headers = [
        "#",
        "Estrategia",
        "Ret",
        "CAGR",
        "MaxDD",
        "Calmar",
        "Sortino",
        "Sharpe",
        "ExBench",
        "ExNada",
        "Fees",
        "Politica",
    ]
    rows = [
        [
            str(e.overall_rank),
            e.strategy_name,
            f"{e.total_return:+.2%}",
            f"{e.cagr:+.2%}",
            f"{e.max_drawdown:.2%}",
            f"{e.calmar_ratio:.2f}",
            f"{e.sortino_ratio:.2f}",
            f"{e.sharpe_ratio:.2f}",
            f"{e.excess_vs_benchmark:+.2%}",
            f"{e.excess_vs_do_nothing:+.2%}",
            f"{e.total_fees_paid:.2f}",
            "OK" if e.policy_compliant else "LAB",
        ]
        for e in report.entries
    ]
    widths = [len(h) for h in headers]
    for r in rows:
        for i, cell in enumerate(r):
            widths[i] = max(widths[i], len(cell))

    def _fmt(cells: list[str]) -> str:
        return " | ".join(cells[i].ljust(widths[i]) for i in range(len(headers)))

    lines = [
        f"TORNEO WALK-FORWARD ({report.start_date}..{report.end_date}) | mode={report.mode} | scope={report.scope}",
        f"Núcleo protegido={report.core_protected} | folds={report.n_folds} | fees={report.fees:.2%} | slippage={report.slippage:.2%}",
        f"Ganador global={report.winner_strategy} | Ganador activo={report.winner_active_strategy}",
        "",
        _fmt(headers),
        "-+-".join("-" * w for w in widths),
    ]
    lines.extend(_fmt(r) for r in rows)
    return "\n".join(lines)


def render_tournament_markdown(report: TournamentReport) -> str:
    """Exporta el torneo comparativo en Markdown determinista."""
    lines = [
        f"# Torneo Comparativo Walk-Forward ({report.start_date} → {report.end_date})",
        "",
        f"- **Modo / Alcance:** `{report.mode}` (`{report.scope}`, `core_protected={report.core_protected}`)",
        f"- **Ventanas:** `train={report.train_window}` / `test={report.test_window}` (`folds={report.n_folds}`, `oos_bars={report.n_oos_bars}`)",
        f"- **Costos:** `fees={report.fees:.2%}`, `slippage={report.slippage:.2%}`",
        f"- **Ganador global:** `{report.winner_strategy}` | **Mejor estrategia activa:** `{report.winner_active_strategy}`",
        "",
        "| # | Estrategia | Retorno | CAGR | Max DD | Calmar | Sortino | Exceso Benchmark | Exceso No Actuar | Fees | Política |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for e in report.entries:
        lines.append(
            f"| {e.overall_rank} | `{e.strategy_name}` | {e.total_return:+.2%} | {e.cagr:+.2%} | "
            f"{e.max_drawdown:.2%} | {e.calmar_ratio:.2f} | {e.sortino_ratio:.2f} | "
            f"{e.excess_vs_benchmark:+.2%} | {e.excess_vs_do_nothing:+.2%} | {e.total_fees_paid:.2f} | "
            f"{'OK' if e.policy_compliant else 'LAB'} |"
        )
    lines.extend(["", f"> {report.decision_protocol_note}"])
    return "\n".join(lines)


def render_tournament_json(report: TournamentReport) -> str:
    """Serializa el reporte del torneo en JSON estricto y determinista."""
    return json.dumps(
        report.to_dict(),
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    )


def _compute_factor_moves(
    exogenous_df: pd.DataFrame | None,
    *,
    start_dt: Any,
    end_dt: Any,
) -> tuple[dict[str, dict[str, Any]], pd.DataFrame]:
    if exogenous_df is None or exogenous_df.empty:
        return {}, pd.DataFrame(columns=["series_id", "date", "dt", "domain", "value"])

    dt_col = "date" if "date" in exogenous_df.columns else "ts"
    records: list[dict[str, Any]] = []
    for rec in exogenous_df.to_dict(orient="records"):
        sid = str(rec.get("series_id", "")).strip().upper()
        val = rec.get("value")
        if not sid or not is_finite_number(val):
            continue
        obs_dt = parse_iso_date(rec.get(dt_col))
        if obs_dt > end_dt:
            continue
        records.append(
            {
                "series_id": sid,
                "date": obs_dt,
                "dt": pd.Timestamp(obs_dt),
                "domain": str(rec.get("domain", "macro")).strip().lower() or "macro",
                "value": float(val),
            }
        )

    if not records:
        return {}, pd.DataFrame(columns=["series_id", "date", "dt", "domain", "value"])

    exo_clean = (
        pd.DataFrame(records)
        .sort_values(["series_id", "date"])
        .drop_duplicates(subset=["series_id", "date"], keep="last")
        .reset_index(drop=True)
    )

    factor_moves: dict[str, dict[str, Any]] = {}
    for sid, grp in exo_clean.groupby("series_id", sort=True):
        in_win = grp[(grp["date"] >= start_dt) & (grp["date"] <= end_dt)].sort_values("date")
        if in_win.empty:
            continue
        pre_win = grp[grp["date"] < start_dt].sort_values("date")
        if len(in_win) == 1 and not pre_win.empty:
            start_row = pre_win.iloc[-1]
        else:
            start_row = in_win.iloc[0]
        end_row = in_win.iloc[-1]

        s_val = float(start_row["value"])
        e_val = float(end_row["value"])
        delta = round(e_val - s_val, 6)
        pct_chg = round((e_val / s_val) - 1.0, 6) if abs(s_val) > 1e-12 else None
        domain = str(end_row["domain"])

        entry: dict[str, Any] = {
            "domain": domain,
            "start_date": start_row["date"].isoformat(),
            "end_date": end_row["date"].isoformat(),
            "start_value": round(s_val, 6),
            "end_value": round(e_val, 6),
            "delta": delta,
            "pct_change": pct_chg,
            "n_obs": int(len(in_win)),
        }
        if sid == "FX_PEN_USD" and e_val > 0:
            entry["fx_return_on_pen"] = round((s_val / e_val) - 1.0, 6)
        if sid == "ONI_ENSO":
            if e_val >= 0.5:
                entry["enso_regime"] = "el_nino"
            elif e_val <= -0.5:
                entry["enso_regime"] = "la_nina"
            else:
                entry["enso_regime"] = "neutro"
        factor_moves[str(sid)] = entry

    return factor_moves, exo_clean


def _compute_pair_sensitivity(
    sec_grid: pd.DataFrame,
    fac_grid: pd.DataFrame,
    *,
    transform: str,
    factor_move: dict[str, Any] | None,
) -> dict[str, Any]:
    aligned = pd.merge_asof(
        sec_grid.sort_values("dt"),
        fac_grid.sort_values("dt"),
        on="dt",
        direction="backward",
    )
    aligned["fac_xform"] = _apply_exogenous_transform(aligned["value"], transform)
    valid = aligned[["sector_ret", "fac_xform"]].dropna()
    valid = valid[
        valid["sector_ret"].map(is_finite_number) & valid["fac_xform"].map(is_finite_number)
    ]
    n_obs = int(len(valid))
    if n_obs < 5:
        return {
            "transform": transform,
            "n_obs": n_obs,
            "corr": None,
            "beta": None,
            "estimated_contribution": None,
            "reason": "historia_insuficiente",
        }

    sec_s = valid["sector_ret"].astype(float)
    fac_s = valid["fac_xform"].astype(float)
    std_sec = float(sec_s.std(ddof=1))
    std_fac = float(fac_s.std(ddof=1))
    if std_sec <= 1e-12 or std_fac <= 1e-12:
        return {
            "transform": transform,
            "n_obs": n_obs,
            "corr": None,
            "beta": None,
            "estimated_contribution": None,
            "reason": "varianza_cero",
        }

    corr = float(sec_s.corr(fac_s))
    var_fac = float(fac_s.var(ddof=1))
    cov_sf = float(sec_s.cov(fac_s))
    beta = cov_sf / var_fac if var_fac > 1e-12 else 0.0

    est_contrib: float | None = None
    if factor_move is not None:
        if transform == "pct_change" and factor_move.get("pct_change") is not None:
            est_contrib = round(beta * float(factor_move["pct_change"]), 6)
        elif transform == "diff" and factor_move.get("delta") is not None:
            est_contrib = round(beta * float(factor_move["delta"]), 6)

    return {
        "transform": transform,
        "n_obs": n_obs,
        "corr": round(max(-1.0, min(1.0, corr)), 6) if math.isfinite(corr) else None,
        "beta": round(beta, 6) if math.isfinite(beta) else None,
        "estimated_contribution": est_contrib,
        "reason": None,
    }


def compute_sector_factor_attribution(
    prices_df: pd.DataFrame,
    *,
    start_date: str,
    end_date: str,
    exogenous_df: pd.DataFrame | None = None,
    sentiment_df: pd.DataFrame | None = None,
    events_df: pd.DataFrame | None = None,
    rubros_catalog: dict[str, Any] | None = None,
    sector_filter: str | None = None,
) -> dict[str, Any]:
    """Capa 1 determinista: atribución y sensibilidad por rubro frente a factores reales."""
    start_dt = parse_iso_date(start_date)
    end_dt = parse_iso_date(end_date)
    if start_dt > end_dt:
        raise ValueError(
            f"start_date ({start_dt.isoformat()}) no puede ser posterior a end_date ({end_dt.isoformat()})."
        )

    ticker_to_sector = _extract_ticker_sector_from_catalog(rubros_catalog)
    clean_px = _prepare_clean_prices_for_returns(
        prices_df,
        ticker_to_sector=ticker_to_sector,
        cutoff=end_dt,
    )
    if clean_px.empty:
        raise ValueError("No hay precios válidos en o antes de end_date para atribución.")

    clean_px = clean_px[(clean_px["date"] >= start_dt) & (clean_px["date"] <= end_dt)].copy()
    if clean_px.empty:
        raise ValueError(
            f"No hay precios en la ventana [{start_dt.isoformat()}, {end_dt.isoformat()}]."
        )

    clean_px["ret"] = clean_px.groupby("ticker", sort=False)["px"].pct_change()
    ret_df = clean_px.dropna(subset=["ret"]).copy()
    ret_df = ret_df[ret_df["ret"].map(is_finite_number)]

    factor_moves, exo_clean = _compute_factor_moves(
        exogenous_df, start_dt=start_dt, end_dt=end_dt
    )
    fx_move = factor_moves.get("FX_PEN_USD")
    fx_return_on_pen = fx_move.get("fx_return_on_pen") if fx_move else None

    # Preparar sentimiento de masas en ventana <= end_dt.
    sent_clean = pd.DataFrame(columns=["sector", "date", "dt", "score"])
    if sentiment_df is not None and not sentiment_df.empty:
        dt_col = "date" if "date" in sentiment_df.columns else "ts"
        s_recs = []
        for rec in sentiment_df.to_dict(orient="records"):
            sec = str(rec.get("sector", "")).strip()
            score = rec.get("score")
            if not sec or not is_finite_number(score):
                continue
            obs_dt = parse_iso_date(rec.get(dt_col))
            if obs_dt <= end_dt:
                s_recs.append(
                    {"sector": sec, "date": obs_dt, "dt": pd.Timestamp(obs_dt), "score": float(score)}
                )
        if s_recs:
            sent_clean = (
                pd.DataFrame(s_recs)
                .groupby(["sector", "date", "dt"], as_index=False)["score"]
                .mean()
                .sort_values(["sector", "date"])
            )

    # Preparar eventos fechados en [start_dt, end_dt].
    events_in_window: list[dict[str, Any]] = []
    if events_df is not None and not events_df.empty:
        dt_col = "date" if "date" in events_df.columns else "ts"
        for rec in events_df.to_dict(orient="records"):
            ev_dt = parse_iso_date(rec.get(dt_col))
            if not (start_dt <= ev_dt <= end_dt):
                continue
            raw_sectors = rec.get("sectors")
            if isinstance(raw_sectors, str):
                sectors_list = json.loads(raw_sectors) if raw_sectors.startswith("[") else [raw_sectors]
            elif isinstance(raw_sectors, list):
                sectors_list = [str(s).strip() for s in raw_sectors if str(s).strip()]
            else:
                sectors_list = []
            events_in_window.append(
                {
                    "event_id": str(rec.get("event_id", "")).strip(),
                    "date": ev_dt.isoformat(),
                    "domain": str(rec.get("domain", "")).strip().lower(),
                    "region": str(rec.get("region", "GLOBAL")).strip().upper(),
                    "sectors": sectors_list,
                    "severity": float(rec.get("severity", 0.0)),
                    "sentiment_score": float(rec.get("sentiment_score", 0.0)),
                    "summary": str(rec.get("summary", "")).strip(),
                    "source": str(rec.get("source", "")).strip(),
                }
            )

    all_sectors = sorted(clean_px["sector"].unique())
    if sector_filter:
        clean_filter = sector_filter.strip()
        if clean_filter not in all_sectors:
            raise ValueError(
                f"Rubro '{clean_filter}' sin precios en la ventana; disponibles: {all_sectors}"
            )

    sectors_out: dict[str, dict[str, Any]] = {}
    ranking: list[dict[str, Any]] = []

    for sec_id in all_sectors:
        sec_px = clean_px[clean_px["sector"] == sec_id]
        sec_rets = (
            ret_df[ret_df["sector"] == sec_id]
            .groupby("date", sort=True)["ret"]
            .mean()
            .reset_index()
            .rename(columns={"ret": "sector_ret"})
        )
        sec_rets["dt"] = pd.to_datetime(sec_rets["date"])

        if not sec_rets.empty:
            cum = (1.0 + sec_rets["sector_ret"]).cumprod()
            ret_usd = float(cum.iloc[-1] - 1.0)
            dd_series = (cum / cum.cummax()) - 1.0
            max_dd = float(dd_series.min())
            vol_ann = (
                float(sec_rets["sector_ret"].std(ddof=1) * math.sqrt(252.0))
                if len(sec_rets) >= 2
                else None
            )
        else:
            t_rets = []
            for _, t_grp in sec_px.groupby("ticker"):
                t_grp = t_grp.sort_values("date")
                if len(t_grp) >= 2 and float(t_grp["px"].iloc[0]) > 0:
                    t_rets.append((float(t_grp["px"].iloc[-1]) / float(t_grp["px"].iloc[0])) - 1.0)
            ret_usd = sum(t_rets) / len(t_rets) if t_rets else 0.0
            max_dd = 0.0
            vol_ann = None

        ret_pen: float | None = None
        fx_contrib_pen: float | None = None
        if fx_return_on_pen is not None:
            ret_pen = ((1.0 + ret_usd) * (1.0 + float(fx_return_on_pen))) - 1.0
            fx_contrib_pen = ret_pen - ret_usd

        sec_sent_win = sent_clean[
            (sent_clean["sector"] == sec_id)
            & (sent_clean["date"] >= start_dt)
            & (sent_clean["date"] <= end_dt)
        ].sort_values("date")
        sent_mean = round(float(sec_sent_win["score"].mean()), 6) if not sec_sent_win.empty else None
        sent_delta = (
            round(float(sec_sent_win["score"].iloc[-1] - sec_sent_win["score"].iloc[0]), 6)
            if len(sec_sent_win) >= 2
            else None
        )

        sensitivities: dict[str, dict[str, Any]] = {}
        if not sec_rets.empty:
            sec_grid = sec_rets[["dt", "sector_ret"]]
            for sid, grp in exo_clean.groupby("series_id", sort=True):
                domain = str(grp["domain"].iloc[-1])
                _, transform = EXOGENOUS_SERIES_SPECS.get(str(sid), (domain, "diff"))
                sensitivities[str(sid)] = _compute_pair_sensitivity(
                    sec_grid,
                    grp[["dt", "value"]],
                    transform=transform,
                    factor_move=factor_moves.get(str(sid)),
                )

            sec_sent_all = sent_clean[sent_clean["sector"] == sec_id].sort_values("date")
            if not sec_sent_all.empty:
                sent_grid = sec_sent_all[["dt", "score"]].rename(columns={"score": "value"})
                sent_move = {"delta": sent_delta, "pct_change": None} if sent_delta is not None else None
                sensitivities["CROWD_SENTIMENT"] = _compute_pair_sensitivity(
                    sec_grid,
                    sent_grid,
                    transform="diff",
                    factor_move=sent_move,
                )

        sec_events = [ev for ev in events_in_window if sec_id in ev["sectors"]]
        sectors_out[sec_id] = {
            "sector": sec_id,
            "tickers": sorted(sec_px["ticker"].unique().tolist()),
            "n_return_days": int(len(sec_rets)),
            "return_usd": round(ret_usd, 6),
            "return_pen": round(ret_pen, 6) if ret_pen is not None else None,
            "fx_contribution_pen": round(fx_contrib_pen, 6) if fx_contrib_pen is not None else None,
            "excess_vs_universe_usd": 0.0,
            "volatility_ann": round(vol_ann, 6) if vol_ann is not None else None,
            "max_drawdown": round(max_dd, 6),
            "sentiment_mean": sent_mean,
            "sentiment_delta": sent_delta,
            "factor_sensitivities": sensitivities,
            "dated_events": sec_events,
        }
        ranking.append(
            {
                "sector": sec_id,
                "return_usd": round(ret_usd, 6),
                "return_pen": round(ret_pen, 6) if ret_pen is not None else None,
            }
        )

    univ_mean = sum(item["return_usd"] for item in ranking) / len(ranking)
    for item in ranking:
        excess = round(item["return_usd"] - univ_mean, 6)
        item["excess_vs_universe_usd"] = excess
        sectors_out[item["sector"]]["excess_vs_universe_usd"] = excess
    ranking.sort(key=lambda r: (-r["return_usd"], r["sector"]))

    if sector_filter:
        sectors_out = {sector_filter.strip(): sectors_out[sector_filter.strip()]}

    return {
        "schema_version": 1,
        "start_date": start_dt.isoformat(),
        "end_date": end_dt.isoformat(),
        "universe_mean_return_usd": round(univ_mean, 6),
        "fx_pen_usd": fx_move,
        "factor_moves": factor_moves,
        "ranking_best_to_worst": ranking,
        "sectors": sectors_out,
    }


def compute_sector_factor_attribution_from_db(
    market_db: str | Path | None,
    *,
    start_date: str,
    end_date: str,
    rubros_path: str | Path | None = None,
    sector_filter: str | None = None,
) -> dict[str, Any]:
    """Lee market.db en :ro hasta end_date y calcula la atribución determinista Capa 1."""
    resolved_rubros = Path(rubros_path or DEFAULT_RUBROS_PATH)
    catalog = load_sector_catalog(resolved_rubros) if resolved_rubros.is_file() else {}
    frames = load_analytics_frames_from_sqlite(
        market_db,
        rubros_path=resolved_rubros,
        as_of=end_date,
    )
    return compute_sector_factor_attribution(
        frames["prices_df"],
        start_date=start_date,
        end_date=end_date,
        exogenous_df=frames["exogenous_df"],
        sentiment_df=frames["sentiment_df"],
        events_df=frames["events_df"],
        rubros_catalog=catalog,
        sector_filter=sector_filter,
    )
