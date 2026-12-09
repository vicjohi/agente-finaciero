"""Respaldo consistente de bases SQLite empaquetado en .tar.gz y cifrado con age (pyrage)."""

from __future__ import annotations

import argparse
import io
import json
import os
import sqlite3
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from dotenv import load_dotenv

DEFAULT_BACKUPS_DIR = Path("/backups")
DEFAULT_MARKET_DB = "/data/market/market.db"
DEFAULT_PERSONAL_DB = "/data/personal/personal.db"
DEFAULT_JOURNAL_DB = "/data/state/journal.db"
DEFAULT_LANCEDB_PATH = "/data/state/lancedb"


def generate_age_keypair() -> tuple[str, str]:
    """Genera un par de claves age (pública, privada) en memoria sin escribir a disco."""
    from pyrage import x25519

    ident = x25519.Identity.generate()
    return str(ident.to_public()), str(ident)


def backup_sqlite_database(src_path: Path, dst_path: Path) -> None:
    """Copia una base SQLite de forma consistente con sqlite3.Connection.backup()."""
    if not src_path.is_file():
        raise FileNotFoundError(f"No existe la base de datos origen: {src_path}")

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    src_conn = sqlite3.connect(f"file:{src_path}?mode=ro", uri=True)
    dst_conn = sqlite3.connect(str(dst_path))
    try:
        src_conn.backup(dst_conn)
        dst_conn.execute("PRAGMA journal_mode=DELETE;")
        dst_conn.commit()
    finally:
        dst_conn.close()
        src_conn.close()


def _resolve_recipient(recipient: str | None) -> tuple[str, Any]:
    from pyrage import x25519

    raw_key = (recipient if recipient is not None else os.getenv("AGE_PUBLIC_KEY", "")).strip()
    if not raw_key:
        raise ValueError(
            "AGE_PUBLIC_KEY no está configurada. Defínela en .env o pásala con --recipient."
        )
    try:
        recipient_obj = x25519.Recipient.from_str(raw_key)
    except Exception as exc:
        raise ValueError(f"Clave pública age inválida: '{raw_key}'") from exc
    return raw_key, recipient_obj


def create_encrypted_backup(
    *,
    recipient: str | None = None,
    output_dir: str | Path | None = None,
    personal_db: str | Path | None = None,
    journal_db: str | Path | None = None,
    market_db: str | Path | None = None,
    lancedb_path: str | Path | None = None,
    timestamp: datetime | None = None,
) -> dict[str, Any]:
    """Respalda las bases existentes y LanceDB en .tar.gz y las cifra con age hacia /backups."""
    load_dotenv()
    from pyrage import encrypt

    public_key_str, recipient_obj = _resolve_recipient(recipient)

    candidates = {
        "personal.db": Path(personal_db or os.getenv("PERSONAL_DB") or DEFAULT_PERSONAL_DB),
        "journal.db": Path(journal_db or os.getenv("JOURNAL_DB") or DEFAULT_JOURNAL_DB),
        "market.db": Path(market_db or os.getenv("MARKET_DB") or DEFAULT_MARKET_DB),
    }
    existing = {name: path for name, path in candidates.items() if path.is_file()}
    if not existing:
        raise FileNotFoundError(
            "No se encontró ninguna base de datos para respaldar "
            f"({', '.join(str(p) for p in candidates.values())})."
        )

    lance_dir = Path(lancedb_path or os.getenv("LANCEDB_PATH") or DEFAULT_LANCEDB_PATH)
    lance_files: list[Path] = (
        sorted(p for p in lance_dir.rglob("*") if p.is_file())
        if lance_dir.is_dir()
        else []
    )

    ts = timestamp or datetime.now(timezone.utc)
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    stamp = ts.strftime("%Y%m%d_%H%M%S")

    out_dir = Path(output_dir or DEFAULT_BACKUPS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"fin_agent_{stamp}.tar.gz.age"

    tar_buffer = io.BytesIO()
    manifest = {
        "created_at": ts.isoformat(),
        "recipient_prefix": public_key_str[:16],
        "databases": sorted(existing.keys()),
        "lancedb_files": len(lance_files),
    }

    with tempfile.TemporaryDirectory(prefix="fin_agent_bkp_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        with tarfile.open(fileobj=tar_buffer, mode="w:gz") as tar:
            for db_name, src_path in existing.items():
                staged_db = tmp_path / db_name
                backup_sqlite_database(src_path, staged_db)
                tar.add(staged_db, arcname=db_name)

            for lfile in lance_files:
                rel = lfile.relative_to(lance_dir).as_posix()
                tar.add(lfile, arcname=f"lancedb/{rel}")

            manifest_bytes = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")
            manifest_info = tarfile.TarInfo(name="manifest.json")
            manifest_info.size = len(manifest_bytes)
            tar.addfile(manifest_info, io.BytesIO(manifest_bytes))

    encrypted_bytes = encrypt(tar_buffer.getvalue(), [recipient_obj])
    out_file.write_bytes(encrypted_bytes)

    return {
        "output_file": str(out_file),
        "databases": sorted(existing.keys()),
        "lancedb_files": len(lance_files),
        "encrypted_bytes": len(encrypted_bytes),
    }


def decrypt_backup_to_dir(
    encrypted_path: str | Path,
    *,
    private_key: str,
    dest_dir: str | Path,
) -> list[Path]:
    """Descifra un archivo .tar.gz.age con pyrage y extrae de forma segura en dest_dir."""
    from pyrage import decrypt, x25519

    enc_file = Path(encrypted_path)
    if not enc_file.is_file():
        raise FileNotFoundError(f"No existe el archivo cifrado: {enc_file}")

    ident = x25519.Identity.from_str(private_key.strip())
    plaintext_tar_gz = decrypt(enc_file.read_bytes(), [ident])

    target_root = Path(dest_dir).resolve()
    target_root.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []

    with tarfile.open(fileobj=io.BytesIO(plaintext_tar_gz), mode="r:gz") as tar:
        for member in tar.getmembers():
            member_path = Path(member.name)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise ValueError(f"Ruta insegura en respaldo tar: '{member.name}'")
            dest_path = (target_root / member_path).resolve()
            if target_root not in dest_path.parents and dest_path != target_root:
                raise ValueError(f"Intento de escape de directorio en tar: '{member.name}'")
            if member.isfile():
                src_fh = tar.extractfile(member)
                if src_fh is not None:
                    dest_path.parent.mkdir(parents=True, exist_ok=True)
                    dest_path.write_bytes(src_fh.read())
                    extracted.append(dest_path)

    return extracted


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Respalda las bases SQLite y las cifra con age (pyrage)."
    )
    parser.add_argument(
        "--keygen",
        action="store_true",
        help="Genera e imprime un par de claves age (sin escribir la clave privada en disco).",
    )
    parser.add_argument(
        "--recipient",
        default=None,
        help="Clave pública age (por defecto AGE_PUBLIC_KEY del entorno).",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_BACKUPS_DIR),
        help="Directorio destino para archivos .tar.gz.age (por defecto /backups).",
    )
    parser.add_argument("--personal-db", default=None)
    parser.add_argument("--journal-db", default=None)
    parser.add_argument("--market-db", default=None)
    parser.add_argument("--lancedb-path", default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.keygen:
        public_key, private_key = generate_age_keypair()
        print("# Guarda la clave privada en un gestor seguro (nunca en el repo ni en .env).")
        print(f"AGE_PUBLIC_KEY={public_key}")
        print(f"AGE_SECRET_KEY={private_key}")
        return 0

    stats = create_encrypted_backup(
        recipient=args.recipient,
        output_dir=args.output_dir,
        personal_db=args.personal_db,
        journal_db=args.journal_db,
        market_db=args.market_db,
        lancedb_path=args.lancedb_path,
    )
    print(
        "[backup] OK | "
        f"file={stats['output_file']} "
        f"dbs={','.join(stats['databases'])} "
        f"lancedb_files={stats['lancedb_files']} "
        f"bytes={stats['encrypted_bytes']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
