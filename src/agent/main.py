"""Consola interactiva (REPL) del servicio agent sobre orchestrator.answer_question."""

from __future__ import annotations

import argparse
from typing import Any, Callable, Sequence

from src.agent.orchestrator import answer_question


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Consola interactiva de fin-agent (estado :ro + decision_gate + RAG + LLM)."
    )
    parser.add_argument(
        "--provider",
        choices=["ollama", "gemini", "hybrid"],
        default=None,
        help="Proveedor LLM explícito (ollama, gemini o hybrid).",
    )
    parser.add_argument("--light", action="store_true", help="Usa el modelo ligero.")
    parser.add_argument(
        "--contribution",
        type=float,
        default=0.0,
        help="Aporte inicial en PEN para evaluar rebalanceo.",
    )
    parser.add_argument("--top-k", type=int, default=4, help="Fragmentos RAG por consulta.")
    parser.add_argument("--no-journal", action="store_true", help="No guarda en journal.db.")
    parser.add_argument("--personal-db", default=None)
    parser.add_argument("--market-db", default=None)
    parser.add_argument("--journal-db", default=None)
    parser.add_argument("--lancedb-path", default=None)
    parser.add_argument("--policy", default=None)
    parser.add_argument("--policy-md", default=None)
    parser.add_argument("--objetivo", default=None)
    return parser


def _print_help() -> None:
    print(
        "Comandos disponibles:\n"
        "  /help                     Muestra esta ayuda\n"
        "  /contribution <PEN>       Fija el aporte en soles para las siguientes preguntas\n"
        "  /provider <ollama|gemini|hybrid>  Cambia el proveedor LLM\n"
        "  /light                    Alterna modelo ligero\n"
        "  /exit | /quit             Salir"
    )


def run_repl(
    args: argparse.Namespace,
    *,
    input_fn: Callable[[str], str] = input,
    answer_fn: Callable[..., Any] = answer_question,
) -> int:
    contribution = float(args.contribution or 0.0)
    provider = args.provider
    light = bool(args.light)

    print(
        f"fin-agent REPL | provider={provider or 'default(hybrid)'} "
        f"light={light} contribution=S/{contribution:.2f} (/help para comandos)"
    )

    while True:
        try:
            raw = input_fn("fin-agent> ")
        except (EOFError, KeyboardInterrupt):
            print("\nSaliendo.")
            return 0

        text = raw.strip()
        if not text:
            continue
        low = text.lower()
        if low in {"/exit", "/quit", "exit", "quit"}:
            print("Saliendo.")
            return 0
        if low == "/help":
            _print_help()
            continue
        if low == "/light":
            light = not light
            print(f"[config] light={light}")
            continue
        if low.startswith("/provider"):
            parts = text.split(maxsplit=1)
            if len(parts) < 2 or parts[1].strip().lower() not in {"ollama", "gemini", "hybrid"}:
                print("[error] Uso: /provider <ollama|gemini|hybrid>")
                continue
            provider = parts[1].strip().lower()
            print(f"[config] provider={provider}")
            continue
        if low.startswith("/contribution"):
            parts = text.split(maxsplit=1)
            if len(parts) < 2:
                print("[error] Uso: /contribution <MONTO_PEN>")
                continue
            try:
                contribution = max(0.0, float(parts[1].strip()))
            except ValueError:
                print("[error] Monto inválido.")
                continue
            print(f"[config] contribution=S/{contribution:.2f}")
            continue

        resp = answer_fn(
            text,
            personal_db=args.personal_db,
            market_db=args.market_db,
            journal_db=args.journal_db,
            lancedb_path=args.lancedb_path,
            policy_path=args.policy,
            policy_md_path=args.policy_md,
            objetivo_path=args.objetivo,
            contribution_base=contribution,
            top_k=args.top_k,
            light=light,
            provider=provider,
            record_journal=not args.no_journal,
        )
        if resp.decision_gate is not None:
            print(
                f"[decision-gate] status={resp.decision_gate.status} "
                f"proposal_hash={resp.proposal_hash or ''}"
            )
        print(resp.answer)
    return 0


def main(
    argv: Sequence[str] | None = None,
    *,
    input_fn: Callable[[str], str] = input,
    answer_fn: Callable[..., Any] = answer_question,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return run_repl(args, input_fn=input_fn, answer_fn=answer_fn)


if __name__ == "__main__":
    raise SystemExit(main())
