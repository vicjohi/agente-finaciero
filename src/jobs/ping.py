"""Verificación de conectividad y salud de infraestructura (Fase 1)."""

from __future__ import annotations

import os
import sqlite3
import tempfile
from pathlib import Path

from dotenv import load_dotenv

from src.agent.llm import (
    DEFAULT_JOURNAL_DB,
    TokenBudgetExceededError,
    ask,
)

DEFAULT_MARKET_DB = "/data/market/market.db"
DEFAULT_PERSONAL_DB = "/data/personal/personal.db"
DEFAULT_LANCEDB_PATH = "/data/state/lancedb"


def check_sqlite(db_path: str | Path, *, writable: bool = True) -> tuple[bool, str]:
    """Verifica apertura de SQLite y modo journal_mode=DELETE."""
    path = Path(db_path)
    try:
        if writable:
            path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(path))
            try:
                mode = conn.execute("PRAGMA journal_mode=DELETE;").fetchone()[0]
                one = conn.execute("SELECT 1;").fetchone()[0]
            finally:
                conn.close()
            if str(mode).lower() != "delete" or one != 1:
                return False, f"{path}: modo inesperado ({mode})"
            return True, f"{path}: OK (journal_mode={mode})"

        if not path.exists():
            return True, f"{path}: SKIP (aún no inicializada en montaje de solo lectura)"

        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            one = conn.execute("SELECT 1;").fetchone()[0]
        finally:
            conn.close()
        if str(mode).lower() != "delete" or one != 1:
            return False, f"{path}: modo incompatible para :ro ({mode})"
        return True, f"{path}: OK solo lectura (journal_mode={mode})"
    except Exception as exc:
        return False, f"{path}: ERROR ({exc})"


def check_lancedb(lancedb_path: str | Path) -> tuple[bool, str]:
    """Verifica acceso a LanceDB en el directorio configurado."""
    path = Path(lancedb_path)
    try:
        import lancedb

        path.mkdir(parents=True, exist_ok=True)
        db = lancedb.connect(str(path))
        tables = db.table_names()
        return True, f"{path}: OK ({len(tables)} tablas)"
    except Exception as exc:
        return False, f"{path}: ERROR ({exc})"


def check_gemini(journal_db: str | Path) -> tuple[bool, str]:
    """Verifica conectividad con la API de Gemini si GEMINI_API_KEY está presente."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return True, "SKIP (GEMINI_API_KEY no configurada)"
    try:
        reply = ask(
            "Responde únicamente: OK",
            light=True,
            provider="gemini",
            purpose="ping",
            db_path=journal_db,
        )
        preview = reply.strip().splitlines()[0][:40] if reply.strip() else "(vacío)"
        return True, f"OK (respuesta='{preview}')"
    except TokenBudgetExceededError as exc:
        return False, f"BLOQUEADO POR PRESUPUESTO ({exc})"
    except Exception as exc:
        return False, f"ERROR ({exc})"


def run_ping(
    *,
    journal_db: str | Path | None = None,
    market_db: str | Path | None = None,
    personal_db: str | Path | None = None,
    lancedb_path: str | Path | None = None,
) -> bool:
    """Ejecuta todas las verificaciones de Fase 1 e imprime el resumen."""
    load_dotenv()

    resolved_journal = Path(journal_db or os.getenv("JOURNAL_DB") or DEFAULT_JOURNAL_DB)
    resolved_market = Path(market_db or os.getenv("MARKET_DB") or DEFAULT_MARKET_DB)
    resolved_personal = Path(personal_db or os.getenv("PERSONAL_DB") or DEFAULT_PERSONAL_DB)
    resolved_lance = Path(lancedb_path or os.getenv("LANCEDB_PATH") or DEFAULT_LANCEDB_PATH)

    # Si /data/state no es escribible (ej. ejecución aislada), usa /tmp como respaldo.
    state_writable = os.access(resolved_journal.parent, os.W_OK) or (
        not resolved_journal.parent.exists()
        and os.access(resolved_journal.parent.parent, os.W_OK)
    )
    if not state_writable:
        tmp_dir = Path(tempfile.gettempdir()) / "fin_agent_ping"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        resolved_journal = tmp_dir / "journal.db"
        resolved_lance = tmp_dir / "lancedb"

    checks = [
        ("SQLite journal.db", check_sqlite(resolved_journal, writable=True)),
        (
            "SQLite market.db",
            check_sqlite(
                resolved_market,
                writable=os.access(resolved_market.parent, os.W_OK),
            ),
        ),
        (
            "SQLite personal.db",
            check_sqlite(
                resolved_personal,
                writable=os.access(resolved_personal.parent, os.W_OK),
            ),
        ),
        ("LanceDB", check_lancedb(resolved_lance)),
        ("Gemini API", check_gemini(resolved_journal)),
    ]

    all_ok = True
    for name, (ok, detail) in checks:
        status = "PASS" if ok else "FAIL"
        print(f"[ping] {status:4s} | {name}: {detail}")
        if not ok:
            all_ok = False
    return all_ok


def main() -> int:
    return 0 if run_ping() else 1


if __name__ == "__main__":
    raise SystemExit(main())
