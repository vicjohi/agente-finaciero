"""CLI para consultar al agente financiero dentro de Docker."""

from __future__ import annotations

import argparse
from typing import Sequence

from src.agent.orchestrator import answer_question


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Consulta al agente financiero combinando estado determinista, RAG y llm.ask()."
    )
    parser.add_argument("question", help="Pregunta o solicitud en lenguaje natural.")
    parser.add_argument(
        "--contribution",
        type=float,
        default=0.0,
        help="Aporte nuevo en moneda_base para evaluar rebalanceo.",
    )
    parser.add_argument(
        "--light",
        action="store_true",
        help="Usa el modelo ligero (LLM_MODEL_LIGHT / OLLAMA_MODEL_LIGHT).",
    )
    parser.add_argument(
        "--provider",
        choices=["ollama", "gemini", "hybrid"],
        default=None,
        help="Proveedor LLM explícito (ollama, gemini o hybrid).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=4,
        help="Número de fragmentos RAG a consultar en LanceDB.",
    )
    parser.add_argument("--personal-db", default=None, help="Ruta a personal.db.")
    parser.add_argument("--market-db", default=None, help="Ruta a market.db.")
    parser.add_argument("--journal-db", default=None, help="Ruta a journal.db.")
    parser.add_argument("--lancedb-path", default=None, help="Ruta a LanceDB.")
    parser.add_argument("--policy", default=None, help="Ruta a config/politica.yaml.")
    parser.add_argument("--policy-md", default=None, help="Ruta a config/politica_inversion.md.")
    parser.add_argument("--objetivo", default=None, help="Ruta a config/objetivo.yaml.")
    parser.add_argument(
        "--no-journal",
        action="store_true",
        help="No registrar esta consulta en journal.db.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    resp = answer_question(
        args.question,
        personal_db=args.personal_db,
        market_db=args.market_db,
        journal_db=args.journal_db,
        lancedb_path=args.lancedb_path,
        policy_path=args.policy,
        policy_md_path=args.policy_md,
        objetivo_path=args.objetivo,
        contribution_base=args.contribution,
        top_k=args.top_k,
        light=args.light,
        provider=args.provider,
        record_journal=not args.no_journal,
    )

    if resp.decision_gate is not None:
        print(
            f"[decision-gate] status={resp.decision_gate.status} "
            f"proposal_hash={resp.proposal_hash or ''}"
        )
        for reason in resp.decision_gate.reasons:
            print(f"  - {reason}")

    if resp.validation is not None:
        estado = "APROBADO" if resp.validation.approved else "RECHAZADO"
        print(f"[validador] {estado} (alertas={len(resp.validation.alerts)})")
        for alert in resp.validation.alerts:
            print(f"  - [{alert.severity}] {alert.code}: {alert.message}")

    if resp.rebalance_plan is not None and resp.rebalance_plan.orders:
        print(
            f"[rebalanceo] liquidez_reservada={resp.rebalance_plan.liquidity_reserved_base:.2f} "
            f"aporte_invertible={resp.rebalance_plan.investable_contribution_base:.2f}"
        )
        for order in resp.rebalance_plan.orders:
            print(
                f"  - {order.action} {order.ticker}: {order.amount_base:.2f} "
                f"(peso {order.current_weight:.2%} -> {order.post_weight:.2%}, "
                f"costo {order.estimated_cost_base:.2f})"
            )

    print("\n=== RESPUESTA DEL AGENTE ===")
    print(resp.answer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
