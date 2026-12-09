"""CLI para sincronizar precios y FX desde market.db (:ro) hacia TimescaleDB."""

from __future__ import annotations

import argparse
from typing import Any, Sequence

from src.db.timescale import (
    ensure_timescale_schema,
    sync_market_sqlite_to_timescale,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sincroniza market.db (:ro) hacia PostgreSQL + TimescaleDB (capa analítica)."
    )
    parser.add_argument("--market-db", default=None, help="Ruta a market.db.")
    parser.add_argument("--rubros", default=None, help="Ruta a config/rubros.yaml.")
    parser.add_argument("--dsn", default=None, help="DSN explícito de TimescaleDB.")
    parser.add_argument(
        "--as-of",
        default=None,
        help="Fecha de corte point-in-time (YYYY-MM-DD, excluye datos posteriores).",
    )
    parser.add_argument(
        "--compute-crowd",
        action="store_true",
        help="Calcula métricas de masas en memoria desde prices_daily (:ro) al sincronizar.",
    )
    parser.add_argument(
        "--init-schema",
        action="store_true",
        help="Aplica sql/timescaledb/init.sql antes de sincronizar.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Calcula los registros a sincronizar sin escribir en TimescaleDB.",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    conn: Any = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.init_schema and not args.dry_run:
        ensure_timescale_schema(dsn=args.dsn, conn=conn)

    stats = sync_market_sqlite_to_timescale(
        args.market_db,
        dsn=args.dsn,
        rubros_path=args.rubros,
        conn=conn,
        as_of=args.as_of,
        compute_crowd=args.compute_crowd,
        dry_run=args.dry_run,
    )
    mode_tag = "DRY_RUN" if args.dry_run else "SYNCED"
    print(
        f"[timescale-sync] {mode_tag} "
        f"prices={stats['prices_synced']} exogenous={stats['exogenous_synced']} "
        f"crowd={stats['crowd_synced']} events={stats['events_synced']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
