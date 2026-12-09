"""CLI para crear y evaluar simulaciones de cartera en PEN con memoria en RAG."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from src.agent.hybrid_review import review_hypothesis
from src.db.rag import TextEmbedder
from src.engine.batch_sweep import (
    render_batch_sweep_table,
    run_batch_sweep_from_db,
)
from src.engine.forward_cohort import (
    evaluate_forward_cohort,
    init_forward_cohort,
    render_forward_init_markdown,
    render_forward_init_table,
    render_forward_markdown,
    render_forward_table,
)
from src.engine.simulation_lab import (
    create_pen_simulation,
    evaluate_simulation,
    render_tournament_json,
    render_tournament_markdown,
    render_tournament_table,
    run_strategy_tournament_from_db,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Laboratorio de simulación PEN y evaluación post-mortem con RAG."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_create = sub.add_parser("create", help="Crea una simulación de inversión en PEN.")
    p_create.add_argument("--capital-pen", type=float, default=1000.0)
    p_create.add_argument("--start-date", default=None, help="Fecha YYYY-MM-DD (opcional).")
    p_create.add_argument("--fee-pct", type=float, default=0.001)
    p_create.add_argument("--fx-spread", type=float, default=0.0)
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
    p_eval.add_argument("--fx-spread", type=float, default=0.0)
    p_eval.add_argument("--pen-cash-yield", type=float, default=0.0)
    p_eval.add_argument("--light", action="store_true", help="Usa LLM_MODEL_LIGHT.")
    p_eval.add_argument("--market-db", default=None)
    p_eval.add_argument("--journal-db", default=None)
    p_eval.add_argument("--lancedb-path", default=None)
    p_eval.add_argument("--policy", default=None)
    p_eval.add_argument("--policy-md", default=None)

    p_tour = sub.add_parser(
        "tournament",
        help="Ejecuta un torneo comparativo walk-forward multi-rubro neto de costos.",
    )
    p_tour.add_argument("--market-db", default=None, help="Ruta a market.db.")
    p_tour.add_argument("--policy", default=None, help="Ruta a config/politica.yaml.")
    p_tour.add_argument("--rubros", default=None, help="Ruta a config/rubros.yaml.")
    p_tour.add_argument("--as-of", default=None, help="Fecha de corte point-in-time (YYYY-MM-DD).")
    p_tour.add_argument(
        "--mode",
        choices=["core_satellite", "lab_only"],
        default="core_satellite",
        help="Protege Núcleo y limita competencia al bloque Satélite (core_satellite) o modo laboratorio.",
    )
    p_tour.add_argument("--train-window", type=int, default=126)
    p_tour.add_argument("--test-window", type=int, default=42)
    p_tour.add_argument("--step", type=int, default=None)
    p_tour.add_argument("--expanding", action="store_true")
    p_tour.add_argument("--initial-cash", type=float, default=10_000.0)
    p_tour.add_argument("--fees", type=float, default=0.001)
    p_tour.add_argument("--slippage", type=float, default=0.0005)
    p_tour.add_argument("--rebalance-freq", default="M")
    p_tour.add_argument("--momentum-lookback", type=int, default=60)
    p_tour.add_argument("--vol-threshold", type=float, default=0.22)
    p_tour.add_argument("--vix-threshold", type=float, default=25.0)
    p_tour.add_argument("--denominate", choices=["USD", "PEN"], default="USD")
    p_tour.add_argument(
        "--format",
        choices=["table", "json", "markdown"],
        default="table",
        help="Formato de salida en stdout.",
    )
    p_tour.add_argument("--out-json", default=None, help="Exporta reporte JSON determinista.")
    p_tour.add_argument("--out-md", default=None, help="Exporta reporte Markdown determinista.")

    p_sweep = sub.add_parser(
        "batch-sweep",
        help="Barrido estratificado multi-ventana con fricción real en PEN y destilación RAG.",
    )
    p_sweep.add_argument("--capital-pen", type=float, default=1500.0)
    p_sweep.add_argument("--horizons", default="90,120", help="Horizontes calendario separados por coma.")
    p_sweep.add_argument("--n-portfolios", type=int, default=400)
    p_sweep.add_argument("--step-days", type=int, default=63)
    p_sweep.add_argument("--fx-spread", type=float, default=0.0035)
    p_sweep.add_argument("--fee-pct", type=float, default=0.001)
    p_sweep.add_argument("--min-fee-usd", type=float, default=1.0)
    p_sweep.add_argument("--slippage", type=float, default=0.0005)
    p_sweep.add_argument("--seed", type=int, default=42)
    p_sweep.add_argument("--market-db", default=None)
    p_sweep.add_argument("--journal-db", default=None)
    p_sweep.add_argument("--lancedb-path", default=None)
    p_sweep.add_argument("--policy", default=None)
    p_sweep.add_argument("--rubros", default=None)
    p_sweep.add_argument("--as-of", default=None)
    p_sweep.add_argument(
        "--format",
        choices=["table", "markdown", "json"],
        default="table",
    )
    p_sweep.add_argument(
        "--review-hybrid",
        action="store_true",
        help="Destila 1 lección consolidada del resumen agregado vía review_hypothesis (Ollama -> Gemini).",
    )
    p_sweep.add_argument("--light-local", action="store_true")
    p_sweep.add_argument("--light-external", action="store_true")

    p_finit = sub.add_parser(
        "forward-init",
        help="Inicializa una cohorte forward-test idempotente de 20-25 carteras en journal.db.",
    )
    p_finit.add_argument("--name", default="cohorte_1500_2026_12")
    p_finit.add_argument("--sweep-id", type=int, default=None)
    p_finit.add_argument("--capital-pen", type=float, default=1500.0)
    p_finit.add_argument("--start-date", default=None)
    p_finit.add_argument("--target-size", type=int, default=24)
    p_finit.add_argument("--exclude-tickers", default="EXUS")
    p_finit.add_argument("--fx-spread", type=float, default=0.0035)
    p_finit.add_argument("--fee-pct", type=float, default=0.001)
    p_finit.add_argument("--min-fee-usd", type=float, default=1.0)
    p_finit.add_argument("--slippage", type=float, default=0.0005)
    p_finit.add_argument("--market-db", default=None)
    p_finit.add_argument("--journal-db", default=None)
    p_finit.add_argument("--format", choices=["table", "markdown", "json"], default="table")

    p_frep = sub.add_parser(
        "forward-report",
        help="Evalúa una cohorte forward-test en vivo (0 tokens) y opcionalmente destila al RAG.",
    )
    p_frep.add_argument("--cohort", default="cohorte_1500_2026_12")
    p_frep.add_argument("--as-of", default=None)
    p_frep.add_argument("--market-db", default=None)
    p_frep.add_argument("--journal-db", default=None)
    p_frep.add_argument("--lancedb-path", default=None)
    p_frep.add_argument("--format", choices=["table", "markdown", "json"], default="table")
    p_frep.add_argument("--compact-json", action="store_true")
    p_frep.add_argument("--review-hybrid", action="store_true")
    p_frep.add_argument("--light-local", action="store_true")
    p_frep.add_argument("--light-external", action="store_true")
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    embedder: TextEmbedder | None = None,
    llm_client: Any = None,
    local_client: Any = None,
    external_client: Any = None,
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
            fx_spread_pct=args.fx_spread,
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
            fx_spread_pct=args.fx_spread,
            pen_cash_yield_anual=args.pen_cash_yield,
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

    if args.command == "tournament":
        report = run_strategy_tournament_from_db(
            args.market_db,
            policy_path=args.policy,
            rubros_path=args.rubros,
            as_of=args.as_of,
            mode=args.mode,
            train_window=args.train_window,
            test_window=args.test_window,
            step=args.step,
            expanding=args.expanding,
            initial_cash=args.initial_cash,
            fees=args.fees,
            slippage=args.slippage,
            rebalance_freq=args.rebalance_freq,
            momentum_lookback=args.momentum_lookback,
            vol_threshold=args.vol_threshold,
            vix_threshold=args.vix_threshold,
            denominate=args.denominate,
        )
        json_text = render_tournament_json(report)
        md_text = render_tournament_markdown(report)
        if args.out_json:
            out_json = Path(args.out_json)
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json_text + "\n", encoding="utf-8")
        if args.out_md:
            out_md = Path(args.out_md)
            out_md.parent.mkdir(parents=True, exist_ok=True)
            out_md.write_text(md_text + "\n", encoding="utf-8")

        if args.format == "json":
            print(json_text)
        elif args.format == "markdown":
            print(md_text)
        else:
            print(render_tournament_table(report))
        return 0

    if args.command == "batch-sweep":
        horizons = tuple(
            int(part.strip())
            for part in str(args.horizons).split(",")
            if part.strip()
        )
        report = run_batch_sweep_from_db(
            args.market_db,
            as_of=args.as_of,
            policy_path=args.policy,
            rubros_path=args.rubros,
            capital_pen=args.capital_pen,
            horizons=horizons,
            n_portfolios=args.n_portfolios,
            step_days=args.step_days,
            fx_spread_pct=args.fx_spread,
            fee_pct=args.fee_pct,
            min_fee_usd=args.min_fee_usd,
            slippage_pct=args.slippage,
            seed=args.seed,
            journal_db=args.journal_db,
            persist=True,
        )
        if args.format == "json":
            print(json.dumps(report.summary, ensure_ascii=False, indent=2))
        elif args.format == "markdown":
            print(report.summary_markdown)
        else:
            print(render_batch_sweep_table(report))

        if args.review_hybrid:
            topic = (
                f"Lecciones del barrido estratificado S/ {report.capital_pen:.0f} "
                f"({report.n_portfolios} carteras, {report.n_evaluations} evaluaciones, "
                f"horizontes {','.join(str(h) for h in report.horizons)}d)"
            )
            rev = review_hypothesis(
                topic,
                sector="cartera_1500_pen",
                deterministic_data=report.summary,
                as_of_date=report.end_date,
                consult_external=None,
                light_local=args.light_local,
                light_external=args.light_external,
                journal_db=args.journal_db,
                lancedb_path=args.lancedb_path,
                rubros_path=args.rubros,
                embedder=embedder,
                local_client=local_client,
                external_client=external_client,
            )
            print(
                "\n[batch-sweep-review] "
                f"review_id={rev.review_id} verdict={rev.verdict} "
                f"external_status={rev.external_status} rag={rev.rag_stats}"
            )
        return 0

    if args.command == "forward-init":
        excluded = tuple(
            part.strip().upper()
            for part in str(args.exclude_tickers).split(",")
            if part.strip()
        )
        res = init_forward_cohort(
            name=args.name,
            market_db=args.market_db,
            journal_db=args.journal_db,
            sweep_id=args.sweep_id,
            start_date=args.start_date,
            capital_pen=args.capital_pen,
            target_size=args.target_size,
            exclude_tickers=excluded,
            fx_spread_pct=args.fx_spread,
            fee_pct=args.fee_pct,
            min_fee_usd=args.min_fee_usd,
            slippage_pct=args.slippage,
        )
        cohort = res["cohort"]
        print(
            f"[forward-init] created={res['created']} name={cohort['name']} "
            f"start={cohort['start_date']} portfolios={len(cohort['portfolios'])}"
        )
        if args.format == "json":
            print(json.dumps(cohort, ensure_ascii=False, indent=2))
        elif args.format == "markdown":
            print(render_forward_init_markdown(cohort))
        else:
            print(render_forward_init_table(cohort))
        return 0

    if args.command == "forward-report":
        report = evaluate_forward_cohort(
            args.cohort,
            market_db=args.market_db,
            journal_db=args.journal_db,
            as_of=args.as_of,
        )
        if args.compact_json:
            print(json.dumps(report["compact_summary"], ensure_ascii=False, indent=2))
        elif args.format == "json":
            print(json.dumps(report, ensure_ascii=False, indent=2))
        elif args.format == "markdown":
            print(render_forward_markdown(report))
        else:
            print(render_forward_table(report))

        if args.review_hybrid:
            topic = (
                f"Corte {report['elapsed_days']}d cohorte {report['cohort_name']} "
                f"({report['start_date']} -> {report['as_of_date']})"
            )
            rev = review_hypothesis(
                topic,
                sector="cohorte_1500_pen",
                deterministic_data=report["compact_summary"],
                as_of_date=report["as_of_date"],
                consult_external=None,
                light_local=args.light_local,
                light_external=args.light_external,
                journal_db=args.journal_db,
                lancedb_path=args.lancedb_path,
                embedder=embedder,
                local_client=local_client,
                external_client=external_client,
            )
            print(
                f"\n[forward-review] review_id={rev.review_id} verdict={rev.verdict} "
                f"external_status={rev.external_status} rag={rev.rag_stats}"
            )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
