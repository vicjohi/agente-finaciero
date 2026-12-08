"""Laboratorio de simulación en PEN, evaluación post-mortem y memoria en RAG."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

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
from src.engine.optimizer import compute_portfolio_metrics, load_price_matrix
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
    thesis_text: str = "",
) -> SimulatedPortfolio:
    """Crea una simulación de cartera desde PEN hacia USD usando market.db en :ro."""
    load_dotenv()

    if capital_pen <= 0:
        raise ValueError("capital_pen debe ser mayor que cero.")

    resolved_policy_path = Path(policy_path or DEFAULT_POLICY_PATH)
    policy = load_policy(resolved_policy_path)
    max_fee = float(policy.get("costo_operacion_max_pct", 0.005))
    if fee_pct < 0 or fee_pct > max_fee:
        raise ValueError(
            f"fee_pct ({fee_pct:.4%}) fuera del límite permitido en política ({max_fee:.4%})."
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
    capital_usd = round(float(capital_pen) * fx_rate, 4)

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
        allocations.append(
            {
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
        )

    exp_ret, exp_vol = _estimate_expected_stats(
        resolved_market, weights, resolved_start, policy
    )
    resolved_thesis = thesis_text.strip() or (
        f"Simulación inicial en PEN ({capital_pen:.2f} PEN @ {fx_rate:.4f} PEN/USD, "
        f"FX {fx_date}) asignada según política vigente con comisión {fee_pct:.2%}."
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
    light: bool = False,
    embedder: TextEmbedder | None = None,
    llm_client: Any = None,
) -> SimulationReviewResult:
    """Evalúa una simulación contra precios reales en market.db (:ro) e indexa lección en RAG."""
    load_dotenv()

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

    actual_value_pen = actual_value_usd / end_fx_rate
    actual_return = (actual_value_usd - capital_usd) / capital_usd if capital_usd > 0 else 0.0
    actual_return_pen = (actual_value_pen - capital_pen) / capital_pen if capital_pen > 0 else 0.0
    fx_return_on_pen = (start_fx_rate / end_fx_rate) - 1.0 if end_fx_rate > 0 else 0.0
    return_diff = actual_return - predicted_return

    # Comparativa contra benchmark_retorno de la política y contra "no hacer nada" (PEN sin invertir).
    resolved_policy_path = Path(policy_path or DEFAULT_POLICY_PATH)
    benchmark_return_usd: float | None = None
    excess_vs_benchmark_usd: float | None = None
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
        except Exception:
            benchmark_return_usd = None
            excess_vs_benchmark_usd = None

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
        "fx_return_on_pen": round(fx_return_on_pen, 6),
        "actual_return_usd": round(actual_return, 6),
        "actual_return_pen": round(actual_return_pen, 6),
        "predicted_return_usd": round(predicted_return, 6),
        "return_diff_usd": round(return_diff, 6),
        "benchmark_return_usd": benchmark_return_usd,
        "excess_vs_benchmark_usd": excess_vs_benchmark_usd,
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
