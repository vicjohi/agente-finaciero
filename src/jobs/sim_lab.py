"""CLI para crear y evaluar simulaciones de cartera en PEN con memoria en RAG."""

from __future__ import annotations

import argparse
from typing import Any, Sequence

from src.db.rag import TextEmbedder
from src.engine.simulation_lab import create_pen_simulation, evaluate_simulation


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Laboratorio de simulación PEN y evaluación post-mortem con RAG."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_create = sub.add_parser("create", help="Crea una simulación de inversión en PEN.")
    p_create.add_argument("--capital-pen", type=float, default=1000.0)
    p_create.add_argument("--start-date", default=None, help="Fecha YYYY-MM-DD (opcional).")
    p_create.add_argument("--fee-pct", type=float, default=0.001)
    p_create.add_argument("--thesis", default="", help="Tesis inicial de la simulación.")
    p_create.add_argument("--market-db", default=None)
    p_create.add_argument("--journal-db", default=None)
    p_create.add_argument("--policy", default=None)

    p_eval = sub.add_parser(
        "evaluate",
        help="Evalúa una simulación existente e indexa el post-mortem en LanceDB.",
    )
    p_eval.add_argument("--id", type=int, required=True, help="ID de la simulación.")
    p_eval.add_argument("--end-date", default=None, help="Fecha de corte YYYY-MM-DD.")
    p_eval.add_argument("--light", action="store_true", help="Usa LLM_MODEL_LIGHT.")
    p_eval.add_argument("--market-db", default=None)
    p_eval.add_argument("--journal-db", default=None)
    p_eval.add_argument("--lancedb-path", default=None)
    p_eval.add_argument("--policy", default=None)
    p_eval.add_argument("--policy-md", default=None)
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    embedder: TextEmbedder | None = None,
    llm_client: Any = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "create":
        sim = create_pen_simulation(
            capital_pen=args.capital_pen,
            start_date=args.start_date,
            market_db=args.market_db,
            journal_db=args.journal_db,
            policy_path=args.policy,
            fee_pct=args.fee_pct,
            thesis_text=args.thesis,
        )
        print(
            "[sim-lab] CREATED "
            f"id={sim.id} start={sim.start_date} "
            f"capital_pen={sim.capital_pen:.2f} fx={sim.fx_rate:.4f} "
            f"capital_usd={sim.capital_usd:.2f} "
            f"exp_ret={sim.expected_return:.2%} exp_vol={sim.expected_volatility:.2%}"
        )
        for item in sim.allocations:
            print(
                f"  - {item['ticker']} ({item['bloque']}): "
                f"peso={item['weight']:.2%} shares={item['shares']:.6f} "
                f"entrada={item['entry_price']:.4f} fee_usd={item['fee_usd']:.2f}"
            )
        return 0

    if args.command == "evaluate":
        rev = evaluate_simulation(
            args.id,
            end_date=args.end_date,
            market_db=args.market_db,
            journal_db=args.journal_db,
            lancedb_path=args.lancedb_path,
            policy_path=args.policy,
            policy_md_path=args.policy_md,
            light=args.light,
            embedder=embedder,
            llm_client=llm_client,
        )
        print(
            "[sim-lab] EVALUATED "
            f"review_id={rev.review_id} sim_id={rev.simulation_id} "
            f"periodo={rev.start_date}..{rev.end_date} "
            f"pred={rev.predicted_return:.2%} real_usd={rev.actual_return:.2%} "
            f"real_pen={rev.actual_return_pen:.2%} diff={rev.return_diff:+.2%} "
            f"rag={rev.rag_stats}"
        )
        print("\n" + rev.analysis_markdown)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
