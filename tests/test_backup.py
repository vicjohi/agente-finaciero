"""Pruebas unitarias offline para respaldos SQLite cifrados con age (pyrage)."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pytest

from src.jobs.backup import (
    create_encrypted_backup,
    decrypt_backup_to_dir,
    generate_age_keypair,
    main as backup_main,
)


def _create_synthetic_db(db_path: Path, table: str, rows: list[tuple[str, float]]) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA journal_mode=DELETE;")
        conn.execute(f"CREATE TABLE {table} (label TEXT PRIMARY KEY, val REAL NOT NULL);")
        conn.executemany(f"INSERT INTO {table} (label, val) VALUES (?, ?);", rows)
        conn.commit()
    finally:
        conn.close()


def test_keygen_genera_claves_age_sin_escribir_en_disco(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    pub, priv = generate_age_keypair()
    assert pub.startswith("age1")
    assert priv.startswith("AGE-SECRET-KEY-1")
    assert list(tmp_path.iterdir()) == []

    rc = backup_main(["--keygen"])
    assert rc == 0
    captured = capsys.readouterr().out
    assert "AGE_PUBLIC_KEY=age1" in captured
    assert "AGE_SECRET_KEY=AGE-SECRET-KEY-1" in captured
    assert list(tmp_path.iterdir()) == []


def test_backup_cifrado_y_restauracion_integridad_sqlite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pub_key, priv_key = generate_age_keypair()
    monkeypatch.setenv("AGE_PUBLIC_KEY", pub_key)

    personal_db = tmp_path / "src" / "personal.db"
    journal_db = tmp_path / "src" / "journal.db"
    market_db = tmp_path / "src" / "market.db"
    backups_dir = tmp_path / "backups"

    _create_synthetic_db(personal_db, "saldos_test", [("bcp_pen", 4500.50), ("ibkr_usd", 12000.0)])
    _create_synthetic_db(journal_db, "diario_test", [("dec_1", 1.0)])
    _create_synthetic_db(market_db, "precios_test", [("VWRA", 132.45)])

    fixed_ts = datetime(2026, 12, 6, 12, 30, 45, tzinfo=timezone.utc)
    stats = create_encrypted_backup(
        output_dir=backups_dir,
        personal_db=personal_db,
        journal_db=journal_db,
        market_db=market_db,
        timestamp=fixed_ts,
    )

    enc_path = Path(stats["output_file"])
    assert enc_path.is_file()
    assert enc_path.name == "fin_agent_20261206_123045.tar.gz.age"
    assert stats["databases"] == ["journal.db", "market.db", "personal.db"]

    raw_cipher = enc_path.read_bytes()
    assert b"bcp_pen" not in raw_cipher
    assert b"SQLite format 3" not in raw_cipher

    restore_dir = tmp_path / "restored"
    extracted = decrypt_backup_to_dir(enc_path, private_key=priv_key, dest_dir=restore_dir)
    extracted_names = {p.name for p in extracted}
    assert {"personal.db", "journal.db", "market.db", "manifest.json"}.issubset(extracted_names)

    manifest = json.loads((restore_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["databases"] == ["journal.db", "market.db", "personal.db"]

    for db_name, table, expected_rows in (
        ("personal.db", "saldos_test", [("bcp_pen", 4500.50), ("ibkr_usd", 12000.0)]),
        ("journal.db", "diario_test", [("dec_1", 1.0)]),
        ("market.db", "precios_test", [("VWRA", 132.45)]),
    ):
        conn = sqlite3.connect(str(restore_dir / db_name))
        try:
            integrity = conn.execute("PRAGMA integrity_check;").fetchone()[0]
            mode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
            rows = conn.execute(f"SELECT label, val FROM {table} ORDER BY label").fetchall()
        finally:
            conn.close()
        assert integrity == "ok"
        assert mode == "delete"
        assert rows == sorted(expected_rows)


def test_backup_falla_sin_clave_publica(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AGE_PUBLIC_KEY", raising=False)
    personal_db = tmp_path / "personal.db"
    _create_synthetic_db(personal_db, "t", [("a", 1.0)])

    with pytest.raises(ValueError, match="AGE_PUBLIC_KEY"):
        create_encrypted_backup(
            output_dir=tmp_path / "backups",
            personal_db=personal_db,
            journal_db=tmp_path / "no_journal.db",
            market_db=tmp_path / "no_market.db",
        )
