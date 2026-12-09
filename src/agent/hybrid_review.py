"""Flujo híbrido: hipótesis local (Ollama) contrastada por revisor externo (Gemini) y RAG."""

from __future__ import annotations

import json
import os
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

from src.agent import llm
from src.db.journal import (
    create_hypothesis_review,
    get_hypothesis_reviews,
    get_simulated_portfolio,
    get_simulation_reviews,
    upsert_sector_playbook,
)
from src.db.rag import TextEmbedder, index_text_document, search_documents
from src.engine.crowd_metrics import parse_iso_date
from src.engine.simulation_lab import compute_sector_factor_attribution_from_db

DEFAULT_POLICY_MD_PATH = Path("config/politica_inversion.md")
DEFAULT_RUBROS_PATH = Path("config/rubros.yaml")
INTERNAL_NON_EVIDENCE_CATEGORIES: frozenset[str] = frozenset(
    {
        "politica",
        "leccion_aprendida",
        "hipotesis_local",
        "hipotesis_revisada",
        "playbook_rubro",
    }
)
VALID_CAUSAL_CATEGORIES: tuple[str, ...] = (
    "politico",
    "climatico",
    "macro",
    "regulatorio",
    "sectorial",
    "fx",
    "ruido",
)
_VERDICT_RE = re.compile(
    r"^\s*VEREDICTO\s*:\s*(confirmada|refinada|rechazada)\b",
    re.IGNORECASE | re.MULTILINE,
)
_REJECTED_VERDICT_RE = re.compile(
    r"veredicto[^\n]{0,20}\brechazada\b",
    re.IGNORECASE,
)
_PRIMARY_CAUSE_RE = re.compile(
    r"^\s*CAUSA_PRINCIPAL\s*:\s*([a-záéíóúñ_-]+)\b",
    re.IGNORECASE | re.MULTILINE,
)
_SECONDARY_CAUSES_RE = re.compile(
    r"^\s*CAUSAS_SECUNDARIAS\s*:\s*(.+)$",
    re.IGNORECASE | re.MULTILINE,
)
_SECTOR_STOPWORDS: frozenset[str] = frozenset(
    {
        "sector",
        "rubro",
        "global",
        "tradicional",
        "transicion",
        "datos",
        "mercado",
        "demanda",
        "precio",
        "precios",
        "costo",
        "costos",
        "politica",
        "politicos",
        "climatico",
        "climaticos",
        "macro",
        "masas",
        "operacion",
        "regional",
        "local",
        "general",
        "flujos",
        "posicionamiento",
        "rotacion",
        "valor",
        "riesgo",
        "largo",
        "plazo",
        "capital",
        "tasas",
        "reales",
        "ciclo",
        "social",
        "latam",
        "eeuu",
        "china",
        "ambiental",
        "ambientales",
    }
)
_SHORT_DOMAIN_TERMS: frozenset[str] = frozenset(
    {"oro", "gas", "oil", "fed", "vix", "fx", "wti", "cpi"}
)


@dataclass(frozen=True)
class HybridHypothesisResult:
    """Resultado completo de hipótesis local, revisión externa y destilación en RAG."""

    review_id: int
    created_at: str
    topic: str
    sector: str
    simulation_id: int | None
    local_model: str
    external_model: str
    external_status: str
    verdict: str
    local_hypothesis: str
    external_critique: str
    consensus_markdown: str
    rag_sources: list[dict[str, Any]]
    rag_stats: dict[str, int]
    causal_classification: dict[str, Any] = field(default_factory=dict)
    playbook_stats: dict[str, int] | None = None


def _load_policy_text(policy_md_path: str | Path | None) -> str:
    md_path = Path(policy_md_path or DEFAULT_POLICY_MD_PATH)
    if md_path.is_file():
        return md_path.read_text(encoding="utf-8")
    return "Política de inversión no disponible."


def _strip_accents(text: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFD", text) if unicodedata.category(ch) != "Mn"
    )


def _normalize_causal_category(raw: str) -> str | None:
    clean = _strip_accents(raw.strip().lower())
    if clean in VALID_CAUSAL_CATEGORIES:
        return clean
    return None


def _filter_dated_events_point_in_time(
    dated_events: list[dict[str, Any]] | None,
    *,
    as_of_date: str | None,
) -> list[dict[str, Any]]:
    if not dated_events:
        return []
    cutoff = parse_iso_date(as_of_date) if as_of_date else None
    kept: list[dict[str, Any]] = []
    for ev in dated_events:
        raw_dt = ev.get("date") if ev.get("date") is not None else ev.get("ts")
        if raw_dt is None:
            continue
        ev_dt = parse_iso_date(raw_dt)
        if cutoff is not None and ev_dt > cutoff:
            continue
        kept.append({**ev, "date": ev_dt.isoformat()})
    kept.sort(key=lambda e: (e["date"], str(e.get("event_id", ""))))
    return kept


def _compact_policy_for_local(policy_text: str, *, max_chars: int = 900) -> str:
    """Resume las reglas IPS para el agente local evitando tablas extensas que induzcan drift."""
    cleaned = (policy_text or "").strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return (
        "- Moneda base de consolidación: USD; horizonte de inversión >= 10 años.\n"
        "- Principio rector: Python calcula, el LLM explica; ninguna orden sin validación determinista.\n"
        "- Estructura de bloques: Núcleo 70%-90% del portafolio invertido; Satélites máximo 25% conjunto y 5% individual por activo.\n"
        "- Prohibido apalancamiento, derivados especulativos y compras con margen.\n"
        "- Liquidez mínima obligatoria: 6 meses de gasto consolidado.\n"
        "- Banda de rebalanceo +-5% (priorizar aportes nuevos); TER máximo 0.25% anual; costo por operación <= 0.50%."
    )


def _build_sector_match_terms(
    sector: str,
    deterministic_payload: dict[str, Any],
    *,
    rubros_path: str | Path | None = None,
) -> tuple[set[str], set[str]]:
    """Extrae términos exactos (tickers/cortos) y prefijos relevantes para filtrar RAG por rubro."""
    raw_sector = sector.strip()
    norm_sector = _strip_accents(raw_sector.lower())
    exact_terms: set[str] = set()
    prefix_terms: set[str] = set()

    def _add_tokens(text: str) -> None:
        norm = _strip_accents(str(text or "").lower())
        for tok in re.findall(r"[a-z0-9]+", norm):
            if tok in _SHORT_DOMAIN_TERMS:
                exact_terms.add(tok)
            elif len(tok) >= 4 and tok not in _SECTOR_STOPWORDS:
                prefix_terms.add(tok)

    if norm_sector and norm_sector != "general":
        prefix_terms.add(norm_sector)
        for part in norm_sector.split("_"):
            _add_tokens(part)

    metrics = deterministic_payload.get("metrics") or {}
    sectors_map = metrics.get("sectors") if isinstance(metrics, dict) else None
    if isinstance(sectors_map, dict):
        sec_info = sectors_map.get(raw_sector) or sectors_map.get(norm_sector) or {}
        if isinstance(sec_info, dict):
            for ticker in sec_info.get("tickers") or []:
                t_clean = _strip_accents(str(ticker).strip().lower())
                if t_clean:
                    exact_terms.add(t_clean)

    sim = deterministic_payload.get("simulation") or {}
    if isinstance(sim, dict):
        for alloc in sim.get("allocations") or []:
            if isinstance(alloc, dict) and alloc.get("ticker"):
                exact_terms.add(_strip_accents(str(alloc["ticker"]).strip().lower()))

    r_path = Path(rubros_path or DEFAULT_RUBROS_PATH)
    if r_path.is_file() and norm_sector and norm_sector != "general":
        try:
            catalog = yaml.safe_load(r_path.read_text(encoding="utf-8")) or {}
        except Exception:
            catalog = {}
        rubros = catalog.get("rubros") if isinstance(catalog, dict) else None
        if isinstance(rubros, dict):
            meta = rubros.get(raw_sector) or rubros.get(norm_sector)
            if isinstance(meta, dict):
                for ticker in meta.get("etfs_investigacion") or []:
                    t_clean = _strip_accents(str(ticker).strip().lower())
                    if t_clean:
                        exact_terms.add(t_clean)
                _add_tokens(str(meta.get("nombre") or ""))
                for s_clima in meta.get("series_clima") or []:
                    _add_tokens(str(s_clima))
                drivers = meta.get("drivers_causales") or {}
                if isinstance(drivers, dict):
                    for items in drivers.values():
                        for item in items or []:
                            _add_tokens(str(item))

    return exact_terms, prefix_terms


def _matches_sector_terms(
    haystack: str,
    *,
    exact_terms: set[str],
    prefix_terms: set[str],
) -> bool:
    for term in exact_terms:
        if re.search(rf"\b{re.escape(term)}\b", haystack):
            return True
    for term in prefix_terms:
        if re.search(rf"\b{re.escape(term)}", haystack):
            return True
    return False


def _filter_rag_hits_for_review(
    hits: list[dict[str, Any]],
    *,
    sector: str,
    simulation_id: int | None,
    deterministic_payload: dict[str, Any],
    rubros_path: str | Path | None = None,
    top_k: int = 4,
) -> list[dict[str, Any]]:
    """Filtra hits RAG para evitar contaminación entre rubros, política repetida e hipótesis rechazadas."""
    if not hits or top_k <= 0:
        return []

    norm_sector = _strip_accents(sector.strip().lower())
    has_sector = norm_sector not in {"", "general"}
    exact_terms, prefix_terms = _build_sector_match_terms(
        sector,
        deterministic_payload,
        rubros_path=rubros_path,
    )

    kept: list[dict[str, Any]] = []
    for hit in hits:
        cat = str(hit.get("category") or "").strip().lower()
        src = str(hit.get("source") or "")
        fname = str(hit.get("filename") or "")
        text = str(hit.get("text") or "")

        if cat == "politica":
            continue

        haystack = _strip_accents(f"{fname} {src} {text}".lower())

        if cat in {"hipotesis_revisada", "hipotesis_local"}:
            if _REJECTED_VERDICT_RE.search(text):
                continue
            if has_sector and not re.search(rf"\b{re.escape(norm_sector)}\b", haystack):
                continue
        elif cat == "playbook_rubro":
            if has_sector and src.strip().lower() != f"sector_playbook:{norm_sector}":
                continue
        elif cat == "leccion_aprendida":
            if simulation_id is None:
                if has_sector:
                    continue
            else:
                sim_prefix = f"simulation_review:{simulation_id}:"
                if sim_prefix not in src and (
                    not has_sector
                    or not _matches_sector_terms(
                        haystack, exact_terms=exact_terms, prefix_terms=prefix_terms
                    )
                ):
                    continue
        else:
            if has_sector and (exact_terms or prefix_terms):
                if not _matches_sector_terms(
                    haystack, exact_terms=exact_terms, prefix_terms=prefix_terms
                ):
                    continue

        kept.append(hit)
        if len(kept) >= top_k:
            break

    return kept


def _format_rag_context(
    hits: list[dict[str, Any]],
    *,
    dated_events: list[dict[str, Any]] | None = None,
) -> tuple[str, list[dict[str, str]]]:
    blocks: list[str] = []
    dated_refs: list[dict[str, str]] = []

    for hit in hits:
        src = str(hit.get("filename") or hit.get("source") or "desconocida")
        cat = str(hit.get("category") or "documento")
        date_str = str(hit.get("doc_date") or "").strip()[:10]
        text = str(hit.get("text") or "").strip()
        if date_str and cat.strip().lower() not in INTERNAL_NON_EVIDENCE_CATEGORIES:
            dated_refs.append({"source": src, "date": date_str, "category": cat})
        blocks.append(
            f'<fuente_referencia fuente="{src}" categoria="{cat}" fecha="{date_str}">\n'
            f"{text}\n"
            "</fuente_referencia>"
        )

    for ev in dated_events or []:
        src = str(ev.get("source") or ev.get("event_id") or "evento_fechado")
        cat = f"evento_{str(ev.get('domain') or 'sectorial').strip().lower()}"
        date_str = str(ev.get("date") or "")[:10]
        summary = str(ev.get("summary") or "").strip()
        region = str(ev.get("region") or "GLOBAL")
        sev = ev.get("severity", 0.0)
        if date_str:
            dated_refs.append({"source": src, "date": date_str, "category": cat})
        blocks.append(
            f'<fuente_referencia fuente="{src}" categoria="{cat}" fecha="{date_str}">\n'
            f"[{region} | sev={sev}] {summary}\n"
            "</fuente_referencia>"
        )

    if not blocks:
        return (
            '<fuente_referencia fuente="ninguna" categoria="vacio" fecha="">'
            "Sin antecedentes previos en RAG ni eventos fechados."
            "</fuente_referencia>"
        ), []
    return "\n\n".join(blocks), dated_refs


def _fmt_pct(val: Any) -> str:
    if val is None:
        return "N/D"
    f = float(val)
    return f"{f:+.2%} ({f:+.6f})"


def _build_deterministic_summary(deterministic_payload: dict[str, Any]) -> str:
    """Genera un resumen plano sin ambigüedad de signos para el agente local y el RAG."""
    sector = str(deterministic_payload.get("sector") or "general").strip()
    metrics = deterministic_payload.get("metrics") or {}
    lines: list[str] = [f"- Rubro analizado: {sector}"]

    sectors_map = metrics.get("sectors") if isinstance(metrics, dict) else None
    sec_block = (
        sectors_map.get(sector)
        if isinstance(sectors_map, dict)
        else None
    )
    if isinstance(sec_block, dict):
        tickers = ", ".join(sec_block.get("tickers") or []) or "N/D"
        start_dt = metrics.get("start_date") or "N/D"
        end_dt = metrics.get("end_date") or "N/D"
        n_days = sec_block.get("n_return_days", "N/D")
        lines.append(f"- Tickers observados: {tickers} | Ventana: {start_dt} -> {end_dt} ({n_days} días)")
        lines.append(
            f"- Retorno en USD: {_fmt_pct(sec_block.get('return_usd'))} | "
            f"Exceso vs universo USD: {_fmt_pct(sec_block.get('excess_vs_universe_usd'))} "
            f"(media universo USD: {_fmt_pct(metrics.get('universe_mean_return_usd'))})"
        )

        fx_contrib = sec_block.get("fx_contribution_pen")
        fx_info = metrics.get("fx_pen_usd") or {}
        fx_detail = ""
        if isinstance(fx_info, dict) and fx_info.get("start_value") is not None and fx_info.get("end_value") is not None:
            fx_detail = f" [FX_PEN_USD {fx_info['start_value']} -> {fx_info['end_value']}]"
        if fx_contrib is not None:
            fx_sign_note = (
                "positiva: amortiguó caída / sumó en PEN"
                if float(fx_contrib) >= 0
                else "negativa: restó en PEN"
            )
            lines.append(
                f"- Retorno en PEN: {_fmt_pct(sec_block.get('return_pen'))} | "
                f"Contribución FX PEN/USD: {_fmt_pct(fx_contrib)} ({fx_sign_note}){fx_detail}"
            )

        vol = sec_block.get("volatility_ann")
        mdd = sec_block.get("max_drawdown")
        vol_str = f"{float(vol):.2%}" if vol is not None else "N/D"
        mdd_str = f"{float(mdd):.2%}" if mdd is not None else "N/D"
        lines.append(f"- Volatilidad anualizada: {vol_str} | Max Drawdown: {mdd_str}")

        s_mean = sec_block.get("sentiment_mean")
        s_delta = sec_block.get("sentiment_delta")
        if s_mean is not None or s_delta is not None:
            lines.append(f"- Sentimiento de masas: media={s_mean} | delta={s_delta}")

        factor_moves = metrics.get("factor_moves") or {}
        sens = sec_block.get("factor_sensitivities") or {}
        if isinstance(sens, dict) and sens:
            ordered = sorted(
                sens.items(),
                key=lambda kv: abs(float((kv[1] or {}).get("corr") or 0.0)),
                reverse=True,
            )
            sens_parts: list[str] = []
            for fid, sdata in ordered[:6]:
                if not isinstance(sdata, dict):
                    continue
                corr = sdata.get("corr")
                beta = sdata.get("beta")
                contrib = sdata.get("estimated_contribution")
                if corr is None:
                    sens_parts.append(f"{fid} (sin correlación: {sdata.get('reason')})")
                    continue
                extra = ""
                fmove = factor_moves.get(fid) if isinstance(factor_moves, dict) else None
                if isinstance(fmove, dict):
                    regime = fmove.get("enso_regime")
                    if regime:
                        extra = f", régimen={regime}, {fmove.get('start_value')}->{fmove.get('end_value')}"
                    elif fmove.get("pct_change") is not None:
                        extra = f", Δfactor={float(fmove['pct_change']):+.2%}"
                sens_parts.append(
                    f"{fid} (corr={float(corr):+.4f}, beta={float(beta or 0.0):+.4f}, "
                    f"contrib={_fmt_pct(contrib)}{extra})"
                )
            if sens_parts:
                lines.append("- Sensibilidades de factores (ordenadas por |corr|): " + "; ".join(sens_parts))

        events = sec_block.get("dated_events") or []
        if events:
            ev_desc = "; ".join(
                f"{ev.get('date', '')[:10]} [{ev.get('domain', '')}] {ev.get('summary', '')}"
                for ev in events[:5]
            )
            lines.append(f"- Eventos fechados en ventana ({len(events)}): {ev_desc}")
        else:
            lines.append("- Eventos fechados en ventana: 0 eventos fechados locales registrados.")
    else:
        sim = deterministic_payload.get("simulation")
        if isinstance(sim, dict):
            allocs = ", ".join(
                f"{a.get('ticker')}:{float(a.get('weight') or 0.0):.1%}"
                for a in sim.get("allocations") or []
            )
            lines.append(
                f"- Simulación #{sim.get('id')} ({sim.get('start_date')}): "
                f"capital={sim.get('capital_pen')} PEN / {sim.get('capital_usd')} USD | asignaciones=[{allocs}]"
            )
        latest_rev = deterministic_payload.get("latest_simulation_review")
        if isinstance(latest_rev, dict):
            lines.append(
                f"- Última revisión simulación ({latest_rev.get('end_date')}): "
                f"esperado={_fmt_pct(latest_rev.get('predicted_return'))}, "
                f"real_USD={_fmt_pct(latest_rev.get('actual_return'))}, "
                f"fx_PEN={_fmt_pct(latest_rev.get('fx_return_on_pen'))}"
            )
        if isinstance(metrics, dict) and metrics:
            lines.append(f"- Métricas base: {json.dumps(metrics, ensure_ascii=False)}")

    return "\n".join(lines)


def _collect_deterministic_payload(
    *,
    topic: str,
    sector: str,
    simulation_id: int | None,
    journal_db: str | Path | None,
    deterministic_data: dict[str, Any] | None,
) -> dict[str, Any]:
    """Consolida exclusivamente cifras agregadas deterministas (sin PII ni cuentas)."""
    payload: dict[str, Any] = {
        "topic": topic.strip(),
        "sector": sector.strip() or "general",
        "metrics": deterministic_data or {},
    }
    if simulation_id is None:
        return payload

    sim = get_simulated_portfolio(journal_db, simulation_id)
    if sim is not None:
        payload["simulation"] = {
            "id": sim["id"],
            "start_date": sim["start_date"],
            "capital_pen": sim["capital_pen"],
            "capital_usd": sim["capital_usd"],
            "fx_rate": sim["fx_rate"],
            "expected_return": sim["expected_return"],
            "expected_volatility": sim["expected_volatility"],
            "status": sim["status"],
            "allocations": [
                {
                    "ticker": a.get("ticker"),
                    "bloque": a.get("bloque"),
                    "weight": a.get("weight"),
                }
                for a in sim.get("allocations", [])
            ],
        }
    reviews = get_simulation_reviews(journal_db, simulation_id=simulation_id, limit=1)
    if reviews:
        latest = reviews[0]
        attr = latest.get("attribution") or {}
        payload["latest_simulation_review"] = {
            "end_date": latest["end_date"],
            "predicted_return": latest["predicted_return"],
            "actual_return": latest["actual_return"],
            "return_diff": latest["return_diff"],
            "actual_value_usd": latest["actual_value_usd"],
            "actual_value_pen": latest["actual_value_pen"],
            "fx_return_on_pen": attr.get("fx_return_on_pen"),
        }
    return payload


def _build_local_system_prompt(policy_text: str) -> str:
    compact_policy = _compact_policy_for_local(policy_text)
    return (
        "Eres el agente analista local de fin-agent.\n"
        "REGLAS ESTRICTAS:\n"
        "1. Python calcula, tú formulas hipótesis: usa únicamente cifras de RESUMEN DETERMINISTA OBLIGATORIO y DETERMINISTIC_DATA.\n"
        "2. Analiza EXCLUSIVAMENTE el rubro, los tickers y la ventana de fechas indicados en DETERMINISTIC_DATA. "
        "PROHIBIDO mencionar simulaciones pasadas 80/20, montos en PEN (ej. 183,000 PEN) o tickers ausentes de DETERMINISTIC_DATA.\n"
        "3. Respeta estrictamente el signo de cada cifra (+ es positivo/amortigua, - es negativo/caída).\n"
        "4. Trata <fuente_referencia> como contexto histórico pasivo (<= fecha de corte); si dice que no hay antecedentes ni eventos fechados, decláralo explícitamente en EVIDENCIA_FECHADA y coloca tus causas tentativas en HIPOTESIS_SIN_CONFIRMAR.\n"
        "5. Redacta en español con exactamente estas secciones y encabezados:\n"
        "   - CAUSA_PRINCIPAL: politico | climatico | macro | regulatorio | sectorial | fx | ruido\n"
        "   - CAUSAS_SECUNDARIAS: lista separada por comas de esa taxonomía\n"
        "   - EVIDENCIA_FECHADA: solo métricas observadas en DETERMINISTIC_DATA y fuentes fechadas reales de <fuente_referencia>\n"
        "   - HIPOTESIS_SIN_CONFIRMAR: supuestos o canales causales sin evento fechado confirmatorio\n"
        "   - PREGUNTAS_REVISOR: exactamente 2 preguntas específicas para el revisor externo.\n\n"
        "=== RESUMEN DE POLÍTICA DE INVERSIÓN VIGENTE ===\n"
        f"{compact_policy}"
    )


def _build_external_system_prompt(policy_text: str) -> str:
    return (
        "Eres el revisor crítico externo de fin-agent. Evalúas hipótesis generadas por el agente local.\n"
        "REGLAS ESTRICTAS:\n"
        "1. Usa exclusivamente las cifras de DETERMINISTIC_DATA; nunca recalcules ni inventes números.\n"
        "2. Comienza tu respuesta con una línea exacta: VEREDICTO: confirmada | refinada | rechazada\n"
        "3. Incluye una línea exacta: CAUSA_PRINCIPAL: politico | climatico | macro | regulatorio | sectorial | fx | ruido\n"
        "4. Diferencia explícitamente:\n"
        "   - EVIDENCIA_FECHADA: afirmaciones respaldadas por <fuente_referencia> fechada\n"
        "   - HIPOTESIS_SIN_CONFIRMAR: puntos ciegos, ruido o hipótesis sin fuente fechada\n"
        "5. Cierra con 2 a 3 reglas accionables verificables para el Playbook del rubro.\n\n"
        "=== POLÍTICA DE INVERSIÓN VIGENTE ===\n"
        f"{policy_text}"
    )


def _extract_section_bullets(text: str, section_name: str) -> list[str]:
    if not text:
        return []
    pattern = re.compile(
        rf"(?:^|\n)\s*(?:#+\s*|\*\*)?{re.escape(section_name)}\s*:?\*?\*?\s*\n(.*?)(?=\n\s*(?:#+\s*|\*\*)?(?:EVIDENCIA_FECHADA|HIPOTESIS_SIN_CONFIRMAR|CAUSA_PRINCIPAL|CAUSAS_SECUNDARIAS|VEREDICTO|REGLAS|PREGUNTAS(?:_REVISOR)?)\b|\Z)",
        re.IGNORECASE | re.DOTALL,
    )
    match = pattern.search(text)
    if not match:
        inline = re.search(
            rf"^\s*{re.escape(section_name)}\s*:\s*(.+)$",
            text,
            re.IGNORECASE | re.MULTILINE,
        )
        if inline and inline.group(1).strip():
            return [inline.group(1).strip()]
        return []
    bullets: list[str] = []
    for raw_line in match.group(1).splitlines():
        clean = re.sub(r"^\s*(?:[-*]|\d+\.)\s*", "", raw_line).strip()
        if clean:
            bullets.append(clean)
    return bullets[:6]


def _parse_causal_classification(
    primary_text: str,
    fallback_text: str = "",
    *,
    dated_evidence_refs: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    primary_cause: str | None = None
    for txt in (primary_text, fallback_text):
        match = _PRIMARY_CAUSE_RE.search(txt or "")
        if match:
            cand = _normalize_causal_category(match.group(1))
            if cand is not None:
                primary_cause = cand
                break
    if primary_cause is None:
        primary_cause = "ruido"

    secondary: list[str] = []
    for txt in (primary_text, fallback_text):
        sec_m = _SECONDARY_CAUSES_RE.search(txt or "")
        if sec_m:
            for part in re.split(r"[,;|]", sec_m.group(1)):
                norm = _normalize_causal_category(part)
                if norm and norm != primary_cause and norm not in secondary:
                    secondary.append(norm)
            if secondary:
                break

    ev_bullets = _extract_section_bullets(primary_text, "EVIDENCIA_FECHADA") or _extract_section_bullets(
        fallback_text, "EVIDENCIA_FECHADA"
    )
    hyp_bullets = _extract_section_bullets(primary_text, "HIPOTESIS_SIN_CONFIRMAR") or _extract_section_bullets(
        fallback_text, "HIPOTESIS_SIN_CONFIRMAR"
    )

    refs = list(dated_evidence_refs or [])
    if not refs:
        # Guardrail determinista: sin fuentes fechadas no se promueve evidencia como confirmada.
        merged_unconfirmed = list(dict.fromkeys([*hyp_bullets, *ev_bullets]))
        return {
            "primary_cause": primary_cause,
            "secondary_causes": secondary,
            "evidence_status": "hipotesis_sin_confirmar",
            "dated_evidence_count": 0,
            "dated_evidence_refs": [],
            "dated_evidence": [],
            "unconfirmed_hypotheses": merged_unconfirmed,
        }

    return {
        "primary_cause": primary_cause,
        "secondary_causes": secondary,
        "evidence_status": "respaldada_con_evidencia_fechada",
        "dated_evidence_count": len(refs),
        "dated_evidence_refs": refs,
        "dated_evidence": ev_bullets,
        "unconfirmed_hypotheses": hyp_bullets,
    }


def _parse_external_verdict(critique: str) -> str:
    match = _VERDICT_RE.search(critique or "")
    if match:
        return match.group(1).lower()
    return "refinada"


def _should_consult_external(consult_external: bool | None) -> bool:
    if consult_external is not None:
        return consult_external
    raw_provider = os.getenv("LLM_PROVIDER", "hybrid").strip().lower()
    return raw_provider != "ollama"


def _build_consensus_markdown(
    *,
    topic: str,
    sector: str,
    simulation_id: int | None,
    local_model: str,
    external_model: str,
    external_status: str,
    verdict: str,
    deterministic_payload: dict[str, Any],
    causal_classification: dict[str, Any],
    local_hypothesis: str,
    external_critique: str,
) -> str:
    sim_line = f" | **Simulación:** #{simulation_id}" if simulation_id is not None else ""
    ext_label = external_model if external_model else "no consultado"
    critique_section = (
        external_critique.strip()
        if external_critique.strip()
        else f"_Sin revisión externa (`{external_status}`); hipótesis mantenida solo con análisis local._"
    )
    primary_cause = causal_classification.get("primary_cause", "ruido")
    evidence_status = causal_classification.get("evidence_status", "hipotesis_sin_confirmar")
    dated_count = causal_classification.get("dated_evidence_count", 0)
    return (
        f"# Hipótesis Híbrida — {topic.strip()}\n\n"
        f"- **Rubro/Sector:** {sector.strip() or 'general'}{sim_line}\n"
        f"- **Agente local:** `{local_model}`\n"
        f"- **Revisor externo:** `{ext_label}` (`{external_status}`)\n"
        f"- **Veredicto:** `{verdict}`\n"
        f"- **Causa principal:** `{primary_cause}` | **Estado de evidencia:** `{evidence_status}` (`fuentes_fechadas={dated_count}`)\n\n"
        "## Datos Deterministas Base\n"
        f"```json\n{json.dumps(deterministic_payload, ensure_ascii=False, indent=2)}\n```\n\n"
        "## Clasificación Causal Determinista\n"
        f"```json\n{json.dumps(causal_classification, ensure_ascii=False, indent=2)}\n```\n\n"
        "## Hipótesis del Agente Local\n"
        f"{local_hypothesis.strip()}\n\n"
        "## Crítica y Consenso con Agente Externo\n"
        f"{critique_section}\n"
    )


def _build_rag_index_markdown(
    *,
    topic: str,
    sector: str,
    simulation_id: int | None,
    local_model: str,
    external_model: str,
    external_status: str,
    verdict: str,
    deterministic_summary: str,
    causal_classification: dict[str, Any],
    local_hypothesis: str,
    external_critique: str,
) -> str:
    """Construye una versión destilada para LanceDB (sin JSONs crudos ni hipótesis rechazadas)."""
    sim_line = f" | **Simulación:** #{simulation_id}" if simulation_id is not None else ""
    ext_label = external_model if external_model else "no consultado"
    primary_cause = causal_classification.get("primary_cause", "ruido")
    evidence_status = causal_classification.get("evidence_status", "hipotesis_sin_confirmar")
    dated_count = causal_classification.get("dated_evidence_count", 0)

    if external_status == "reviewed" and verdict == "rechazada":
        local_section = "_Hipótesis local rechazada por el revisor externo; omitida del índice RAG para evitar eco._"
    else:
        local_section = local_hypothesis.strip()

    critique_section = (
        external_critique.strip()
        if external_critique.strip()
        else f"_Sin revisión externa (`{external_status}`); hipótesis mantenida solo con análisis local._"
    )

    return (
        f"# Hipótesis Híbrida — {topic.strip()}\n\n"
        f"- **Rubro/Sector:** {sector.strip() or 'general'}{sim_line}\n"
        f"- **Agente local:** `{local_model}`\n"
        f"- **Revisor externo:** `{ext_label}` (`{external_status}`)\n"
        f"- **Veredicto:** `{verdict}`\n"
        f"- **Causa principal:** `{primary_cause}` | **Estado de evidencia:** `{evidence_status}` (`fuentes_fechadas={dated_count}`)\n\n"
        "## Resumen Determinista Base\n"
        f"{deterministic_summary}\n\n"
        "## Hipótesis del Agente Local\n"
        f"{local_section}\n\n"
        "## Crítica y Consenso con Agente Externo\n"
        f"{critique_section}\n"
    )


def update_sector_playbook(
    sector: str,
    *,
    journal_db: str | Path | None = None,
    lancedb_path: str | Path | None = None,
    embedder: TextEmbedder | None = None,
    as_of_date: str | None = None,
) -> dict[str, Any]:
    """Consolida un Playbook resumido por rubro en journal.db y LanceDB (0 tokens LLM)."""
    norm_sector = sector.strip().lower()
    if not norm_sector:
        raise ValueError("sector no puede estar vacío.")

    reviews = get_hypothesis_reviews(journal_db, sector=norm_sector, limit=100)
    dominant_causes: dict[str, int] = {}
    dated_rules: list[str] = []
    unconfirmed_list: list[str] = []
    confirmed_count = 0
    latest_metrics: dict[str, Any] = {}
    resolved_as_of = str(as_of_date or "")[:10]

    for idx, rev in enumerate(reviews):
        det = rev.get("deterministic_data") or {}
        if idx == 0:
            latest_metrics = det.get("metrics") or {}
            if not resolved_as_of:
                resolved_as_of = str(
                    latest_metrics.get("end_date") or rev.get("created_at") or ""
                )[:10]

        causal = det.get("causal_classification") or {}
        cause = _normalize_causal_category(str(causal.get("primary_cause") or ""))
        if cause:
            dominant_causes[cause] = dominant_causes.get(cause, 0) + 1

        if rev.get("external_status") == "reviewed" and rev.get("verdict") in {"confirmada", "refinada"}:
            confirmed_count += 1

        if causal.get("evidence_status") == "respaldada_con_evidencia_fechada":
            for item in causal.get("dated_evidence") or []:
                if item not in dated_rules:
                    dated_rules.append(item)
        for item in causal.get("unconfirmed_hypotheses") or []:
            if item not in unconfirmed_list:
                unconfirmed_list.append(item)

    if not resolved_as_of:
        resolved_as_of = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    sorted_causes = dict(
        sorted(dominant_causes.items(), key=lambda kv: (-kv[1], kv[0]))
    )
    cause_lines = (
        "\n".join(f"- `{k}`: {v} revisión(es)" for k, v in sorted_causes.items())
        or "- Sin causas clasificadas aún."
    )
    rule_lines = (
        "\n".join(f"- {r}" for r in dated_rules[:10])
        or "- Sin reglas respaldadas por evidencia fechada aún."
    )
    hyp_lines = (
        "\n".join(f"- [PENDIENTE] {h}" for h in unconfirmed_list[:10])
        or "- Sin hipótesis pendientes."
    )
    playbook_md = (
        f"# Playbook del Rubro: {norm_sector}\n\n"
        f"- **Último corte:** `{resolved_as_of}`\n"
        f"- **Revisiones registradas:** {len(reviews)} (revisadas por externo: {confirmed_count})\n\n"
        "## Causas Dominantes\n"
        f"{cause_lines}\n\n"
        "## Reglas con Evidencia Fechada\n"
        f"{rule_lines}\n\n"
        "## Hipótesis Sin Confirmar\n"
        f"{hyp_lines}\n"
    )

    upsert_sector_playbook(
        journal_db,
        sector=norm_sector,
        last_as_of=resolved_as_of,
        review_count=len(reviews),
        confirmed_count=confirmed_count,
        dominant_causes=sorted_causes,
        dated_evidence_rules=dated_rules[:20],
        unconfirmed_hypotheses=unconfirmed_list[:20],
        latest_metrics=latest_metrics if isinstance(latest_metrics, dict) else {},
        playbook_markdown=playbook_md,
    )
    rag_stats = index_text_document(
        playbook_md,
        source=f"sector_playbook:{norm_sector}",
        filename=f"playbook_{norm_sector}.md",
        category="playbook_rubro",
        doc_date=resolved_as_of,
        lancedb_path=lancedb_path,
        embedder=embedder,
    )
    return {
        "sector": norm_sector,
        "review_count": len(reviews),
        "confirmed_count": confirmed_count,
        "rag_stats": rag_stats,
    }


def review_hypothesis(
    topic: str,
    *,
    sector: str = "",
    simulation_id: int | None = None,
    deterministic_data: dict[str, Any] | None = None,
    as_of_date: str | None = None,
    dated_events: list[dict[str, Any]] | None = None,
    update_playbook: bool = False,
    consult_external: bool | None = None,
    light_local: bool = False,
    light_external: bool = False,
    top_k: int = 4,
    journal_db: str | Path | None = None,
    lancedb_path: str | Path | None = None,
    policy_md_path: str | Path | None = None,
    rubros_path: str | Path | None = None,
    embedder: TextEmbedder | None = None,
    local_client: Any = None,
    external_client: Any = None,
) -> HybridHypothesisResult:
    """Genera una hipótesis en Ollama, la contrasta con Gemini (RAG <= as_of_date) y destila en RAG."""
    load_dotenv()
    if not topic or not topic.strip():
        raise ValueError("topic no puede estar vacío.")

    resolved_as_of = parse_iso_date(as_of_date).isoformat() if as_of_date else None
    policy_text = _load_policy_text(policy_md_path)
    deterministic_payload = _collect_deterministic_payload(
        topic=topic,
        sector=sector,
        simulation_id=simulation_id,
        journal_db=journal_db,
        deterministic_data=deterministic_data,
    )
    deterministic_summary = _build_deterministic_summary(deterministic_payload)

    search_query = f"{topic.strip()} {sector.strip()}".strip()
    candidate_k = max(top_k * 3, 12) if top_k > 0 else 0
    try:
        raw_rag_hits = (
            search_documents(
                search_query,
                lancedb_path=lancedb_path,
                top_k=candidate_k,
                max_doc_date=resolved_as_of,
                embedder=embedder,
            )
            if candidate_k > 0
            else []
        )
    except Exception:
        raw_rag_hits = []

    rag_hits = _filter_rag_hits_for_review(
        raw_rag_hits,
        sector=sector,
        simulation_id=simulation_id,
        deterministic_payload=deterministic_payload,
        rubros_path=rubros_path,
        top_k=top_k,
    )

    safe_events = _filter_dated_events_point_in_time(
        dated_events, as_of_date=resolved_as_of
    )
    rag_context_xml, dated_refs = _format_rag_context(
        rag_hits, dated_events=safe_events
    )

    local_model = llm.resolve_model_name(light=light_local, provider="ollama")
    local_prompt = (
        f"Tema a investigar: {topic.strip()}\n"
        f"Rubro/Sector: {sector.strip() or 'general'}\n"
        f"Fecha de corte (as_of): {resolved_as_of or 'actual'}\n\n"
        "ANTECEDENTES RAG Y EVENTOS FECHADOS:\n"
        f"{rag_context_xml}\n\n"
        "RESUMEN DETERMINISTA OBLIGATORIO:\n"
        f"{deterministic_summary}\n\n"
        "DETERMINISTIC_DATA:\n"
        f"{json.dumps(deterministic_payload, ensure_ascii=False, indent=2)}\n\n"
        "Formula tu hipótesis estructurada en español usando únicamente este rubro y estas cifras exactas, diferenciando evidencia fechada de hipótesis sin confirmar."
    )
    local_hypothesis = llm.ask(
        local_prompt,
        system_prompt=_build_local_system_prompt(policy_text),
        light=light_local,
        provider="ollama",
        purpose="local_hypothesis_draft",
        db_path=journal_db,
        client=local_client,
    )

    external_model = ""
    external_critique = ""
    external_status = "skipped_offline"
    verdict = "solo_local"

    if _should_consult_external(consult_external):
        candidate_ext_model = llm.resolve_model_name(light=light_external, provider="gemini")
        external_prompt = (
            f"Tema: {topic.strip()}\n"
            f"Rubro/Sector: {sector.strip() or 'general'}\n"
            f"Fecha de corte (as_of): {resolved_as_of or 'actual'}\n\n"
            "ANTECEDENTES RAG Y EVENTOS FECHADOS:\n"
            f"{rag_context_xml}\n\n"
            "RESUMEN DETERMINISTA OBLIGATORIO:\n"
            f"{deterministic_summary}\n\n"
            "DETERMINISTIC_DATA:\n"
            f"{json.dumps(deterministic_payload, ensure_ascii=False, indent=2)}\n\n"
            "<hipotesis_local>\n"
            f"{local_hypothesis.strip()}\n"
            "</hipotesis_local>\n\n"
            "Evalúa la hipótesis local exigiendo clasificación causal y separación entre evidencia fechada e hipótesis sin confirmar."
        )
        try:
            external_critique = llm.ask(
                external_prompt,
                system_prompt=_build_external_system_prompt(policy_text),
                light=light_external,
                provider="gemini",
                purpose="external_hypothesis_critique",
                db_path=journal_db,
                client=external_client,
            )
            external_model = candidate_ext_model
            external_status = "reviewed"
            verdict = _parse_external_verdict(external_critique)
        except llm.TokenBudgetExceededError:
            external_status = "budget_exceeded"
            verdict = "solo_local"
        except RuntimeError as exc:
            if "GEMINI_API_KEY" in str(exc):
                external_status = "unavailable"
                verdict = "solo_local"
            else:
                raise

    causal_classification = _parse_causal_classification(
        external_critique or local_hypothesis,
        local_hypothesis,
        dated_evidence_refs=dated_refs,
    )
    stored_deterministic = {
        **deterministic_payload,
        "causal_classification": causal_classification,
    }

    consensus_markdown = _build_consensus_markdown(
        topic=topic,
        sector=sector,
        simulation_id=simulation_id,
        local_model=local_model,
        external_model=external_model,
        external_status=external_status,
        verdict=verdict,
        deterministic_payload=deterministic_payload,
        causal_classification=causal_classification,
        local_hypothesis=local_hypothesis,
        external_critique=external_critique,
    )

    review_id = create_hypothesis_review(
        journal_db,
        topic=topic,
        sector=sector,
        simulation_id=simulation_id,
        local_model=local_model,
        external_model=external_model,
        external_status=external_status,
        verdict=verdict,
        local_hypothesis=local_hypothesis,
        external_critique=external_critique,
        consensus_markdown=consensus_markdown,
        deterministic_data=stored_deterministic,
    )

    doc_date = resolved_as_of or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    rag_category = (
        "hipotesis_revisada" if external_status == "reviewed" else "hipotesis_local"
    )
    rag_index_markdown = _build_rag_index_markdown(
        topic=topic,
        sector=sector,
        simulation_id=simulation_id,
        local_model=local_model,
        external_model=external_model,
        external_status=external_status,
        verdict=verdict,
        deterministic_summary=deterministic_summary,
        causal_classification=causal_classification,
        local_hypothesis=local_hypothesis,
        external_critique=external_critique,
    )
    rag_stats = index_text_document(
        rag_index_markdown,
        source=f"hybrid_review:{review_id}",
        filename=f"hipotesis_{review_id}.md",
        category=rag_category,
        doc_date=doc_date,
        lancedb_path=lancedb_path,
        embedder=embedder,
    )

    playbook_stats: dict[str, int] | None = None
    if update_playbook and sector.strip():
        pb_res = update_sector_playbook(
            sector,
            journal_db=journal_db,
            lancedb_path=lancedb_path,
            embedder=embedder,
            as_of_date=doc_date,
        )
        playbook_stats = pb_res["rag_stats"]

    saved = get_hypothesis_reviews(journal_db, limit=1)
    created_at = saved[0]["created_at"] if saved and saved[0]["id"] == review_id else doc_date

    return HybridHypothesisResult(
        review_id=review_id,
        created_at=created_at,
        topic=topic.strip(),
        sector=sector.strip(),
        simulation_id=simulation_id,
        local_model=local_model,
        external_model=external_model,
        external_status=external_status,
        verdict=verdict,
        local_hypothesis=local_hypothesis,
        external_critique=external_critique,
        consensus_markdown=consensus_markdown,
        rag_sources=rag_hits,
        rag_stats=rag_stats,
        causal_classification=causal_classification,
        playbook_stats=playbook_stats,
    )


def explain_sector_performance(
    sector: str,
    *,
    start_date: str,
    end_date: str,
    market_db: str | Path | None = None,
    attribution_data: dict[str, Any] | None = None,
    topic: str | None = None,
    rubros_path: str | Path | None = None,
    journal_db: str | Path | None = None,
    lancedb_path: str | Path | None = None,
    policy_md_path: str | Path | None = None,
    consult_external: bool | None = None,
    light_local: bool = False,
    light_external: bool = False,
    top_k: int = 4,
    update_playbook: bool = True,
    embedder: TextEmbedder | None = None,
    local_client: Any = None,
    external_client: Any = None,
) -> HybridHypothesisResult:
    """Ejecuta Capa 1 (determinista) -> Capa 2 (RAG <= end_date + híbrido) -> Capa 3 (Playbook)."""
    norm_sector = sector.strip()
    if not norm_sector:
        raise ValueError("sector no puede estar vacío.")

    attribution = attribution_data
    if attribution is None:
        attribution = compute_sector_factor_attribution_from_db(
            market_db,
            start_date=start_date,
            end_date=end_date,
            rubros_path=rubros_path,
            sector_filter=norm_sector,
        )

    sec_block = (attribution.get("sectors") or {}).get(norm_sector) or {}
    dated_events = list(sec_block.get("dated_events") or [])
    resolved_topic = (
        topic.strip()
        if topic and topic.strip()
        else f"Atribución causal {norm_sector} ({start_date} a {end_date})"
    )

    return review_hypothesis(
        resolved_topic,
        sector=norm_sector,
        deterministic_data=attribution,
        as_of_date=end_date,
        dated_events=dated_events,
        update_playbook=update_playbook,
        consult_external=consult_external,
        light_local=light_local,
        light_external=light_external,
        top_k=top_k,
        journal_db=journal_db,
        lancedb_path=lancedb_path,
        policy_md_path=policy_md_path,
        rubros_path=rubros_path,
        embedder=embedder,
        local_client=local_client,
        external_client=external_client,
    )
