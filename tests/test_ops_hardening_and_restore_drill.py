"""Pruebas deterministas de hardening operativo (scripts) y simulacro de restauración age."""

from __future__ import annotations

import sqlite3
import subprocess
from pathlib import Path

import pytest

from src.jobs.backup import (
    create_encrypted_backup,
    generate_age_keypair,
    verify_backup_restore,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_synthetic_db(path: Path, table: str) -> None:
    conn = sqlite3.connect(str(path))
    try:
        conn.execute("PRAGMA journal_mode=DELETE;")
        conn.execute(f"CREATE TABLE {table} (id INTEGER PRIMARY KEY, val TEXT NOT NULL);")
        conn.execute(f"INSERT INTO {table} (val) VALUES ('synthetic-ok');")
        conn.commit()
    finally:
        conn.close()


def test_synthetic_encrypted_backup_and_restore_drill(tmp_path: Path) -> None:
    """Simulacro completo en memoria/tmp: cifra con age efímero y valida integridad + journal_mode."""
    pub_key, priv_key = generate_age_keypair()

    market_db = tmp_path / "market.db"
    journal_db = tmp_path / "journal.db"
    personal_db = tmp_path / "personal_synthetic.db"
    lancedb_dir = tmp_path / "lancedb"
    out_dir = tmp_path / "backups"

    _make_synthetic_db(market_db, "prices")
    _make_synthetic_db(journal_db, "decisions")
    _make_synthetic_db(personal_db, "positions")
    lancedb_dir.mkdir(parents=True, exist_ok=True)
    (lancedb_dir / "manifest.bin").write_bytes(b"synthetic-lance-index")

    stats = create_encrypted_backup(
        recipient=pub_key,
        output_dir=out_dir,
        market_db=market_db,
        journal_db=journal_db,
        personal_db=personal_db,
        lancedb_path=lancedb_dir,
        keep=3,
    )
    enc_file = Path(stats["output_file"])
    assert enc_file.is_file()
    assert stats["lancedb_files"] == 1
    assert sorted(stats["databases"]) == ["journal.db", "market.db", "personal.db"]

    result = verify_backup_restore(enc_file, private_key=priv_key)
    assert result["ok"] is True
    assert result["lancedb_files"] == 1
    for db_name in ("journal.db", "market.db", "personal.db"):
        assert result["databases"][db_name]["integrity"] == "ok"
        assert result["databases"][db_name]["journal_mode"] == "delete"


def test_restore_drill_rejects_wrong_key_and_corrupted_ciphertext(tmp_path: Path) -> None:
    pub_key, priv_key = generate_age_keypair()
    _, other_priv_key = generate_age_keypair()

    market_db = tmp_path / "market.db"
    _make_synthetic_db(market_db, "prices")
    out_dir = tmp_path / "backups"

    stats = create_encrypted_backup(
        recipient=pub_key,
        output_dir=out_dir,
        market_db=market_db,
        journal_db=tmp_path / "missing_journal.db",
        personal_db=tmp_path / "missing_personal.db",
        lancedb_path=tmp_path / "missing_lance",
    )
    enc_file = Path(stats["output_file"])

    with pytest.raises(Exception):
        verify_backup_restore(enc_file, private_key=other_priv_key)

    corrupted = tmp_path / "corrupted.tar.gz.age"
    raw = bytearray(enc_file.read_bytes())
    raw[-1] ^= 0xFF
    corrupted.write_bytes(bytes(raw))
    with pytest.raises(Exception):
        verify_backup_restore(corrupted, private_key=priv_key)


def test_ops_scripts_pass_bash_syntax_and_have_error_traps() -> None:
    scripts_dir = REPO_ROOT / "scripts"
    if not scripts_dir.is_dir():
        pytest.skip("scripts/ no se copia en la imagen Docker mínima; validado en host por backup_restore_drill.sh")
    scripts = [
        scripts_dir / "ops_alert_lib.sh",
        scripts_dir / "daily_ops.sh",
        scripts_dir / "weekly_ops.sh",
        scripts_dir / "backup_restore_drill.sh",
        scripts_dir / "run_scheduled_ops.sh",
    ]
    for script in scripts:
        assert script.is_file(), f"Falta script {script}"
        proc = subprocess.run(
            ["bash", "-n", str(script)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Error de sintaxis en {script}: {proc.stderr}"

    for guarded in ("daily_ops.sh", "weekly_ops.sh", "backup_restore_drill.sh"):
        text = (REPO_ROOT / "scripts" / guarded).read_text(encoding="utf-8")
        assert "ops_alert_lib.sh" in text
        assert "ops_install_error_trap" in text
