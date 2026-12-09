"""CLI determinista para mapa de calor multi-rubro y correlaciones móviles exógenas."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

import yaml
from dotenv import load_dotenv

from src.db.timescale import (
    DEFAULT_RUBROS_PATH,
    load_analytics_frames_from_sqlite,
    load_analytics_frames_from_timescale,
    load_sector_catalog,
)
from src.engine.sector_heatmap import (
    build_sector_heatmap_payload,
    render_heatmap_cli_table,
    render_heatmap_json,
    render_heatmap_markdown,
)

DEFAULT_POLICY_PATH = Path("config/politica.yaml")


def _load_policy_readonly(policy_path: str | Path | None) -> dict[str, Any]:
    path = Path(policy_path or DEFAULT_POLICY_PATH)
    if not path.is_file():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return data if isinstance(data, dict) else {}


def generate_sector_heatmap(
    *,
    source: str = "sqlite",
    market_db: str | Path | None = None,
    dsn: str | None = None,
    conn: Any = None,
    rubros_path: str | Path | None = None,
    policy_path: str | Path | None = None,
    as_of: str | None = None,
    sector: str | None = None,
) -> dict[str, Any]:
    """Carga datos (:ro o TimescaleDB) y genera el payload determinista multi-rubro."""
    load_dotenv()
    resolved_rubros = Path(rubros_path or DEFAULT_RUBROS_PATH)
    rubros_catalog = load_sector_catalog(resolved_rubros)
    policy_config = _load_policy_readonly(policy_path)

    norm_source = source.strip().lower()
    if norm_source == "sqlite":
        frames = load_analytics_frames_from_sqlite(
            market_db,
            rubros_path=resolved_rubros,
            as_of=as_of,
        )
        source_label = "sqlite_ro"
    elif norm_source == "timescaledb":
        frames = load_analytics_frames_from_timescale(
            dsn=dsn,
            conn=conn,
            as_of=as_of,
        )
        source_label = "timescaledb"
    else:
        raise ValueError(f"Fuente no soportada: {source!r}. Use 'sqlite' o 'timescaledb'.")

    return build_sector_heatmap_payload(
        frames["prices_df"],
        exogenous_df=frames["exogenous_df"],
        sentiment_df=frames["sentiment_df"],
        events_df=frames["events_df"],
        rubros_catalog=rubros_catalog,
        policy_config=policy_config,
        as_of=as_of,
        sector_filter=sector,
        source=source_label,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Genera el mapa de calor multi-rubro y matriz de correlaciones 30d/90d."
    )
    parser.add_argument(
        "--source",
        choices=["sqlite", "timescaledb"],
        default="sqlite",
        help="Origen de datos analíticos (default: sqlite en modo :ro).",
    )
    parser.add_argument("--market-db", default=None, help="Ruta a market.db.")
    parser.add_argument("--dsn", default=None, help="DSN explícito de TimescaleDB.")
    parser.add_argument(
        "--rubros",
        default=str(DEFAULT_RUBROS_PATH),
        help="Ruta a config/rubros.yaml.",
    )
    parser.add_argument(
        "--policy",
        default=str(DEFAULT_POLICY_PATH),
        help="Ruta a config/politica.yaml.",
    )
    parser.add_argument(
        "--as-of",
        default=None,
        help="Fecha de corte point-in-time (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--sector",
        default=None,
        help="Filtrar salida a un rubro específico (ej. mineria_metales).",
    )
    parser.add_argument(
        "--format",
        choices=["table", "json", "markdown"],
        default="table",
        help="Formato de salida en stdout.",
    )
    parser.add_argument(
        "--out-json",
        default=None,
        help="Ruta opcional para exportar JSON determinista.",
    )
    parser.add_argument(
        "--out-md",
        default=None,
        help="Ruta opcional para exportar Markdown determinista.",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    conn: Any = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    payload = generate_sector_heatmap(
        source=args.source,
        market_db=args.market_db,
        dsn=args.dsn,
        conn=conn,
        rubros_path=args.rubros,
        policy_path=args.policy,
        as_of=args.as_of,
        sector=args.sector,
    )

    json_text = render_heatmap_json(payload)
    md_text = render_heatmap_markdown(payload)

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
        print(render_heatmap_cli_table(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
