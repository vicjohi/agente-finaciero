"""Pruebas unitarias offline para Fase 2 y Fase 3 (sin internet ni Gemini)."""

from __future__ import annotations

import hashlib
import math
import re
import shutil
import sqlite3
import zlib
from pathlib import Path

import pytest

from src.db.rag import (
    chunk_text,
    extract_text_from_pdf,
    index_documents,
    search_documents,
)
from src.db.schema import connect_sqlite, init_market_db, init_personal_db
from src.engine.validator import (
    load_policy,
    validate_from_personal_db,
    validate_portfolio,
)
from src.jobs.ingest_docs import ingest_documents
from src.jobs.ingest_personal import (
    collect_csv_files,
    ingest_csv_files,
    upsert_fx_reference,
)
from src.jobs.sync_market import sync_market

ROOT_DIR = Path(__file__).resolve().parent.parent
FIXTURES_DIR = ROOT_DIR / "tests" / "fixtures"
POLICY_MD = ROOT_DIR / "config" / "politica_inversion.md"
POLICY_YAML = ROOT_DIR / "config" / "politica.yaml"


class _DeterministicHashEmbedder:
    """Embedder determinista en Python puro para pruebas RAG sin red ni torch."""

    def __init__(self, dims: int = 32) -> None:
        self.dims = dims

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dims
            tokens = re.findall(r"[a-z0-9áéíóúñ]+", text.lower())
            for tok in tokens:
                digest = hashlib.sha256(tok.encode("utf-8")).digest()
                idx = int.from_bytes(digest[:2], "big") % self.dims
                sign = 1.0 if digest[2] % 2 == 0 else -1.0
                vec[idx] += sign
            norm = math.sqrt(sum(v * v for v in vec))
            if norm > 0:
                vec = [v / norm for v in vec]
            else:
                vec[0] = 1.0
            vectors.append(vec)
        return vectors


def _build_minimal_pdf(path: Path, text: str) -> None:
    """Construye un PDF mínimo válido con stream comprimido zlib para pruebas."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    content_stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
    compressed = zlib.compress(content_stream)
    pdf_bytes = (
        b"%PDF-1.4\n"
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
        b"3 0 obj << /Type /Page /Parent 2 0 R /Contents 4 0 R >> endobj\n"
        + f"4 0 obj << /Length {len(compressed)} /Filter /FlateDecode >>\nstream\n".encode(
            "ascii"
        )
        + compressed
        + b"\nendstream\nendobj\n%%EOF\n"
    )
    path.write_bytes(pdf_bytes)


def test_rag_extraccion_pdf_y_chunking(tmp_path: Path) -> None:
    pdf_path = tmp_path / "factsheet_ib01.pdf"
    _build_minimal_pdf(pdf_path, "IB01 Treasury Bond UCITS TER 0.07% acumulacion")
    extracted = extract_text_from_pdf(pdf_path)
    assert "IB01 Treasury Bond UCITS" in extracted

    long_text = "\n\n".join(
        [f"Parrafo {i}: contenido financiero UCITS de prueba." for i in range(40)]
    )
    chunks = chunk_text(long_text, chunk_size=220, overlap=40)
    assert len(chunks) >= 3
    assert all(len(c) <= 220 for c in chunks)


def test_ingest_docs_idempotencia_actualizacion_y_busqueda(tmp_path: Path) -> None:
    inbox_dir = tmp_path / "inbox"
    inbox_dir.mkdir()
    lancedb_dir = tmp_path / "lancedb"
    embedder = _DeterministicHashEmbedder()

    shutil.copy2(FIXTURES_DIR / "sample_factsheet.md", inbox_dir / "sample_factsheet.md")
    shutil.copy2(FIXTURES_DIR / "sample_tax_rule.txt", inbox_dir / "sample_tax_rule.txt")
    _build_minimal_pdf(
        inbox_dir / "etf_aggu_factsheet.pdf",
        "AGGU Global Aggregate Bond UCITS USD Hedged TER 0.10%",
    )

    first = ingest_documents(
        config_doc=POLICY_MD,
        inbox_dir=inbox_dir,
        lancedb_path=lancedb_dir,
        embedder=embedder,
    )
    assert first["indexed"] == 4
    assert first["updated"] == 0
    assert first["skipped"] == 0
    assert first["chunks_added"] >= 4

    # Segunda ejecución sin cambios: 100% idempotente.
    second = ingest_documents(
        config_doc=POLICY_MD,
        inbox_dir=inbox_dir,
        lancedb_path=lancedb_dir,
        embedder=embedder,
    )
    assert second["indexed"] == 0
    assert second["updated"] == 0
    assert second["skipped"] == 4
    assert second["chunks_added"] == 0

    # Si cambia el contenido de un documento, reemplaza solo ese documento sin duplicar.
    tax_file = inbox_dir / "sample_tax_rule.txt"
    tax_file.write_text(
        tax_file.read_text(encoding="utf-8") + "\nNota adicional de vigencia.",
        encoding="utf-8",
    )
    third = ingest_documents(
        config_doc=POLICY_MD,
        inbox_dir=inbox_dir,
        lancedb_path=lancedb_dir,
        embedder=embedder,
    )
    assert third["indexed"] == 0
    assert third["updated"] == 1
    assert third["skipped"] == 3

    # Búsqueda semántica general y filtrada por categoría.
    hits = search_documents(
        "UCITS acumulacion Irlanda dividendos",
        lancedb_path=lancedb_dir,
        top_k=3,
        embedder=embedder,
    )
    assert len(hits) >= 1
    assert all({"source", "category", "doc_date", "content_hash", "text"}.issubset(h) for h in hits)

    policy_hits = search_documents(
        "banda rebalanceo liquidez nucleo",
        lancedb_path=lancedb_dir,
        category="politica",
        top_k=3,
        embedder=embedder,
    )
    assert len(policy_hits) >= 1
    assert all(h["category"] == "politica" for h in policy_hits)


def test_sqlite_journal_mode_delete_y_compatibilidad_ro(tmp_path: Path) -> None:
    market_db = tmp_path / "market.db"
    personal_db = tmp_path / "personal.db"

    init_market_db(market_db)
    init_personal_db(personal_db, moneda_base="USD")

    for db_file in (market_db, personal_db):
        with connect_sqlite(db_file, read_only=True) as conn:
            mode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
            assert mode == "delete"
        assert not Path(f"{db_file}-wal").exists()
        assert not Path(f"{db_file}-shm").exists()


def test_sync_market_idempotente_sin_internet(tmp_path: Path) -> None:
    market_db = tmp_path / "market.db"

    def fake_prices(tickers: list[str], period: str) -> list[dict]:
        return [
            {
                "ticker": "VWRA",
                "date": "2026-12-04",
                "open": 132.0,
                "high": 133.5,
                "low": 131.5,
                "close": 133.0,
                "volume": 12000,
                "currency": "USD",
            },
            {
                "ticker": "AGGU",
                "date": "2026-12-04",
                "close": 5.42,
                "currency": "USD",
            },
        ]

    def fake_fx(pairs: list[tuple[str, str]], period: str) -> list[dict]:
        return [
            {
                "base_currency": "PEN",
                "quote_currency": "USD",
                "date": "2026-12-04",
                "rate": 0.2703,
            }
        ]

    first = sync_market(
        db_path=market_db,
        policy_path=POLICY_YAML,
        price_fetcher=fake_prices,
        fx_fetcher=fake_fx,
    )
    assert first["etfs_synced"] == 12
    assert first["prices_inserted"] == 2
    assert first["fx_inserted"] == 1

    second = sync_market(
        db_path=market_db,
        policy_path=POLICY_YAML,
        price_fetcher=fake_prices,
        fx_fetcher=fake_fx,
    )
    assert second["prices_inserted"] == 0
    assert second["prices_updated"] == 2
    assert second["fx_inserted"] == 0
    assert second["fx_updated"] == 1

    with connect_sqlite(market_db, read_only=True) as conn:
        assert conn.execute("SELECT COUNT(*) FROM prices_daily").fetchone()[0] == 2
        assert conn.execute("SELECT COUNT(*) FROM fx_rates").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM etf_metadata").fetchone()[0] == 12


def test_ingest_personal_idempotente_dry_run_y_vistas_multimoneda(tmp_path: Path) -> None:
    personal_db = tmp_path / "personal.db"
    csv_file = FIXTURES_DIR / "sample_transactions.csv"

    # --dry-run antes de crear BD: reporta 12 filas y no crea personal.db.
    dry = ingest_csv_files(
        [csv_file],
        db_path=personal_db,
        policy_path=POLICY_YAML,
        dry_run=True,
    )
    assert dry == {"files": 1, "inserted": 12, "duplicates": 0}
    assert not personal_db.exists()

    # Ingesta real + tasa FX PEN -> USD (1 PEN = 0.27 USD).
    first = ingest_csv_files(
        [csv_file],
        db_path=personal_db,
        policy_path=POLICY_YAML,
        dry_run=False,
    )
    assert first == {"files": 1, "inserted": 12, "duplicates": 0}

    upsert_fx_reference(
        personal_db,
        [{"currency": "PEN", "rate_to_base": 0.27, "as_of_date": "2026-11-30"}],
        moneda_base="USD",
    )

    # Segunda ejecución: 0 insertadas, 12 duplicados omitidos.
    second = ingest_csv_files(
        [csv_file],
        db_path=personal_db,
        policy_path=POLICY_YAML,
        dry_run=False,
    )
    assert second == {"files": 1, "inserted": 0, "duplicates": 12}

    with connect_sqlite(personal_db, read_only=True) as conn:
        mode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
        assert mode == "delete"

        gastos = conn.execute(
            "SELECT year_month, total_gasto_base FROM v_gasto_mensual ORDER BY year_month"
        ).fetchall()
        # 3700 PEN * 0.27 = 999.0 USD por mes.
        assert [(r["year_month"], r["total_gasto_base"]) for r in gastos] == [
            ("2026-10", pytest.approx(999.0)),
            ("2026-11", pytest.approx(999.0)),
        ]

        bloques = {
            r["bloque"]: (r["valor_base"], r["peso_portafolio_invertido"])
            for r in conn.execute("SELECT * FROM v_pesos_bloque").fetchall()
        }
        # Nucleo: VWRA (6600) + AGGU (2000) = 8600; Satelites: IUIT (450) + DTLA (450) + IGLN (500) = 1400.
        # Total invertido = 10000 -> nucleo=0.86, satelites=0.14.
        assert bloques["nucleo"][0] == pytest.approx(8600.0)
        assert bloques["satelites"][0] == pytest.approx(1400.0)
        assert bloques["liquidez"][0] == pytest.approx(1000.0)
        assert bloques["nucleo"][1] == pytest.approx(0.86, rel=1e-4)
        assert bloques["satelites"][1] == pytest.approx(0.14, rel=1e-4)

        liq = conn.execute("SELECT * FROM v_liquidez_meses").fetchone()
        # bank_usd: 7000 USD; bank_pen: (7400-3700)*2 = 7400 PEN * 0.27 = 1998 USD -> efectivo liq = 8998 USD.
        # IB01 (bloque liquidez) = 1000 USD -> liquidez total = 9998 USD / 999 USD = ~10.008 meses.
        assert liq["liquidez_efectivo_base"] == pytest.approx(8998.0)
        assert liq["liquidez_etf_base"] == pytest.approx(1000.0)
        assert liq["liquidez_total_base"] == pytest.approx(9998.0)
        assert liq["meses_liquidez"] == pytest.approx(9998.0 / 999.0, rel=1e-3)

        patrimonio = conn.execute("SELECT * FROM v_patrimonio_consolidado").fetchone()
        assert patrimonio["portafolio_invertido_base"] == pytest.approx(10000.0)
        assert patrimonio["meses_liquidez"] == pytest.approx(9998.0 / 999.0, rel=1e-3)

    # Validación integrada desde vistas :ro contra politica.yaml.
    res = validate_from_personal_db(
        personal_db,
        policy_path=POLICY_YAML,
        target_weights={
            "VWRA": 0.66,
            "AGGU": 0.20,
            "IUIT": 0.045,
            "DTLA": 0.045,
            "IGLN": 0.05,
        },
    )
    assert res.approved is True
    assert res.alerts == []


def test_validator_aprobacion_y_rechazos_deterministas() -> None:
    policy = load_policy(POLICY_YAML)

    # Caso 1: Cartera y operación cumplen toda la política.
    ok_res = validate_portfolio(
        policy=policy,
        asset_weights={"VWRA": 0.77, "AGGU": 0.19, "IUIT": 0.04},
        target_weights={"VWRA": 0.76, "AGGU": 0.20, "IUIT": 0.04},
        block_weights={"nucleo": 0.88, "satelites": 0.12},
        satellite_weights={"IUIT": 0.04, "IGLN": 0.04},
        liquidity_months=6.5,
        asset_ters={"VWRA": 0.0022, "AGGU": 0.0010, "IUIT": 0.0015},
        proposed_trades=[{"ticker": "VWRA", "amount_base": 1000.0, "estimated_cost_base": 3.0}],
    )
    assert ok_res.approved is True
    assert ok_res.alerts == []

    # Caso 2: Desviación de banda de rebalanceo > 5%.
    band_res = validate_portfolio(
        policy=policy,
        asset_weights={"VWRA": 0.87, "AGGU": 0.13},
        target_weights={"VWRA": 0.80, "AGGU": 0.20},
        liquidity_months=7.0,
    )
    assert band_res.approved is False
    assert {a.code for a in band_res.alerts} == {"REBALANCE_BAND_EXCEEDED"}

    # Caso 3: Colchón de liquidez insuficiente (< 6 meses).
    liq_res = validate_portfolio(
        policy=policy,
        liquidity_months=4.2,
    )
    assert liq_res.approved is False
    assert [a.code for a in liq_res.alerts] == ["LIQUIDITY_BELOW_MIN"]

    # Caso 4: TER por encima de ter_max (0.0025).
    ter_res = validate_portfolio(
        policy=policy,
        asset_ters={"VWRA": 0.0022, "CARO": 0.0045},
    )
    assert ter_res.approved is False
    assert len(ter_res.alerts) == 1
    assert ter_res.alerts[0].code == "TER_EXCEEDED"
    assert ter_res.alerts[0].asset == "CARO"

    # Caso 5: Costo de operación, núcleo < 70% y satélite individual > 5% / total > 25%.
    multi_res = validate_portfolio(
        policy=policy,
        block_weights={"nucleo": 0.65, "satelites": 0.35},
        satellite_weights={"IUIT": 0.08},
        liquidity_months=6.0,
        proposed_trades=[{"ticker": "IUIT", "cost_pct": 0.008}],
    )
    assert multi_res.approved is False
    codes = {a.code for a in multi_res.alerts}
    assert {
        "NUCLEO_BELOW_MIN",
        "SATELITES_ABOVE_MAX_TOTAL",
        "SATELITE_ASSET_ABOVE_MAX",
        "TRADE_COST_EXCEEDED",
    }.issubset(codes)


def test_collect_csv_files_ignora_raw_y_dry_run_valida_account_id(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    raw_dir = inbox / "raw"
    raw_dir.mkdir(parents=True)
    (raw_dir / "interbank_prueba.csv").write_text(
        "Fecha;Descripcion;Cargo\n01/12/2026;Compra;10.00\n",
        encoding="utf-8",
    )
    norm_file = inbox / "ibk_norm.csv"
    norm_file.write_text(
        "date,account_id,tx_type,amount,currency\n2026-12-01,ibk_pen,expense,-10.0,PEN\n",
        encoding="utf-8",
    )

    collected = collect_csv_files(inbox)
    assert collected == [norm_file]

    personal_db = tmp_path / "personal.db"
    bad_csv = tmp_path / "sin_account.csv"
    bad_csv.write_text("Fecha,Descripcion,Monto\n2026-12-01,Compra,-10\n", encoding="utf-8")

    with pytest.raises(ValueError, match="account_id"):
        ingest_csv_files([bad_csv], db_path=personal_db, policy_path=POLICY_YAML, dry_run=True)
    assert not personal_db.exists()
