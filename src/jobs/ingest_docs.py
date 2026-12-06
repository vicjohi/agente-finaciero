"""CLI para indexar documentos de config/ e inbox/ en LanceDB de forma idempotente."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from dotenv import load_dotenv

from src.db.rag import (
    SUPPORTED_EXTENSIONS,
    TextEmbedder,
    index_documents,
)

DEFAULT_CONFIG_DOC = Path("config/politica_inversion.md")
DEFAULT_INBOX_DIR = Path("inbox")


def _resolve_default_inbox() -> Path:
    container_inbox = Path("/inbox")
    return container_inbox if container_inbox.is_dir() else DEFAULT_INBOX_DIR


def collect_document_paths(
    config_doc: Path | None = None,
    inbox_dir: Path | None = None,
) -> list[Path]:
    """Reúne la política de inversión y los documentos soportados en inbox/."""
    resolved_config = config_doc if config_doc is not None else DEFAULT_CONFIG_DOC
    resolved_inbox = inbox_dir if inbox_dir is not None else _resolve_default_inbox()

    paths: list[Path] = []
    if resolved_config.is_file() and resolved_config.suffix.lower() in SUPPORTED_EXTENSIONS:
        paths.append(resolved_config)

    if resolved_inbox.is_dir():
        inbox_files = sorted(
            p
            for p in resolved_inbox.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        paths.extend(inbox_files)

    return paths


def ingest_documents(
    *,
    config_doc: str | Path | None = None,
    inbox_dir: str | Path | None = None,
    lancedb_path: str | Path | None = None,
    embedder: TextEmbedder | None = None,
    dry_run: bool = False,
) -> dict[str, int]:
    """Indexa los documentos descubiertos en LanceDB sin duplicar registros."""
    load_dotenv()
    cfg_path = Path(config_doc) if config_doc is not None else DEFAULT_CONFIG_DOC
    inb_path = Path(inbox_dir) if inbox_dir is not None else _resolve_default_inbox()

    paths = collect_document_paths(config_doc=cfg_path, inbox_dir=inb_path)
    return index_documents(
        paths,
        lancedb_path=lancedb_path,
        embedder=embedder,
        dry_run=dry_run,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Indexa config/politica_inversion.md y documentos de inbox/ en LanceDB."
    )
    parser.add_argument(
        "--config-doc",
        default=str(DEFAULT_CONFIG_DOC),
        help="Ruta a la política de inversión en Markdown.",
    )
    parser.add_argument(
        "--inbox",
        default=str(_resolve_default_inbox()),
        help="Directorio inbox con documentos Markdown/PDF/TXT.",
    )
    parser.add_argument(
        "--lancedb-path",
        default=None,
        help="Ruta al directorio de LanceDB (por defecto LANCEDB_PATH).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Simula la indexación sin escribir en LanceDB.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    stats = ingest_documents(
        config_doc=args.config_doc,
        inbox_dir=args.inbox,
        lancedb_path=args.lancedb_path,
        dry_run=args.dry_run,
    )
    print(
        "[ingest-docs] "
        f"indexed={stats['indexed']} updated={stats['updated']} "
        f"skipped={stats['skipped']} chunks={stats['chunks_added']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
