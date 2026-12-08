"""CLI para generar hipótesis locales (Ollama), contrastarlas con Gemini e indexar en RAG."""

from __future__ import annotations

import argparse
from typing import Any, Sequence

from src.agent.hybrid_review import review_hypothesis
from src.db.rag import TextEmbedder


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Revisión híbrida de hipótesis: agente local (Ollama) + revisor externo (Gemini)."
    )
    parser.add_argument("topic", help="Tema o hipótesis financiera/sectorial a evaluar.")
    parser.add_argument("--sector", default="", help="Rubro o sector (ej. energia, mineria, tecnologia).")
    parser.add_argument("--simulation-id", type=int, default=None, help="ID de simulación en journal.db.")
    parser.add_argument(
        "--local-only",
        action="store_true",
        help="Ejecuta solo con el agente local sin consultar al agente externo.",
    )
    parser.add_argument(
        "--light-local",
        action="store_true",
        help="Usa OLLAMA_MODEL_LIGHT en el agente local.",
    )
    parser.add_argument(
        "--light-external",
        action="store_true",
        help="Usa LLM_MODEL_LIGHT en el revisor externo.",
    )
    parser.add_argument("--top-k", type=int, default=4, help="Fragmentos RAG previos a consultar.")
    parser.add_argument("--journal-db", default=None, help="Ruta a journal.db.")
    parser.add_argument("--lancedb-path", default=None, help="Ruta a LanceDB.")
    parser.add_argument("--policy-md", default=None, help="Ruta a config/politica_inversion.md.")
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    embedder: TextEmbedder | None = None,
    local_client: Any = None,
    external_client: Any = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    result = review_hypothesis(
        args.topic,
        sector=args.sector,
        simulation_id=args.simulation_id,
        consult_external=False if args.local_only else None,
        light_local=args.light_local,
        light_external=args.light_external,
        top_k=args.top_k,
        journal_db=args.journal_db,
        lancedb_path=args.lancedb_path,
        policy_md_path=args.policy_md,
        embedder=embedder,
        local_client=local_client,
        external_client=external_client,
    )

    print(
        "[hybrid-review] "
        f"id={result.review_id} verdict={result.verdict} "
        f"external_status={result.external_status} "
        f"local={result.local_model} external={result.external_model or 'none'} "
        f"rag={result.rag_stats}"
    )
    print("\n" + result.consensus_markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
