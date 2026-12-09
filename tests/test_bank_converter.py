"""Pruebas unitarias offline para el conversor de extractos bancarios de Perú."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from src.db.schema import connect_sqlite
from src.jobs.convert_bank_csv import (
    OUTPUT_COLUMNS,
    convert_bank_file,
    main as convert_main,
)
from src.jobs.ingest_personal import ingest_csv_files, upsert_fx_reference

ROOT_DIR = Path(__file__).resolve().parent.parent
FIXTURES_DIR = ROOT_DIR / "tests" / "fixtures"
CATEGORIES_YAML = ROOT_DIR / "config" / "categorias_bancos.yaml"
POLICY_YAML = ROOT_DIR / "config" / "politica.yaml"
RAW_BCP = FIXTURES_DIR / "raw_bcp_sample.csv"
RAW_YAPE = FIXTURES_DIR / "raw_yape_sample.csv"


def _read_normalized(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        return list(reader.fieldnames or []), list(reader)


def test_convert_bcp_y_compatibilidad_exacta_14_columnas(tmp_path: Path) -> None:
    out_csv = tmp_path / "bcp_normalized.csv"
    stats = convert_bank_file(
        RAW_BCP,
        out_csv,
        bank="bcp",
        account_id="bcp_pen",
        account_name="Cuenta Sueldo BCP",
        account_type="checking",
        currency="PEN",
        is_liquid=1,
        categories_path=CATEGORIES_YAML,
    )

    assert stats["rows_written"] == 6
    assert stats["rows_skipped"] == 0

    headers, rows = _read_normalized(out_csv)
    assert headers == OUTPUT_COLUMNS
    assert len(headers) == 14

    assert rows[0]["date"] == "2026-11-05"
    assert rows[0]["tx_type"] == "income"
    assert rows[0]["category"] == "salario"
    assert float(rows[0]["amount"]) == pytest.approx(5500.00)

    assert rows[1]["tx_type"] == "expense"
    assert rows[1]["category"] == "alimentacion"
    assert float(rows[1]["amount"]) == pytest.approx(285.40)

    assert rows[2]["category"] == "servicios"
    assert float(rows[2]["amount"]) == pytest.approx(145.60)
    assert rows[3]["category"] == "vivienda"
    assert rows[4]["category"] == "salud"
    assert rows[5]["category"] == "transporte"

    for row in rows:
        assert row["account_id"] == "bcp_pen"
        assert row["account_name"] == "Cuenta Sueldo BCP"
        assert row["account_type"] == "checking"
        assert row["is_liquid"] == "1"
        assert row["currency"] == "PEN"
        assert row["ticker"] == ""
        assert row["quantity"] == "0"
        assert row["price"] == "0"
        assert row["fee"] == "0"
        assert float(row["amount"]) > 0


def test_convert_yape_delimitador_punto_y_coma_y_fechas_con_hora(tmp_path: Path) -> None:
    out_csv = tmp_path / "yape_normalized.csv"
    stats = convert_bank_file(
        RAW_YAPE,
        out_csv,
        bank="yape",
        account_id="yape_pen",
        account_name="Billetera Yape",
        currency="PEN",
        is_liquid=1,
        categories_path=CATEGORIES_YAML,
    )

    assert stats["rows_written"] == 4
    headers, rows = _read_normalized(out_csv)
    assert headers == OUTPUT_COLUMNS

    assert rows[0]["date"] == "2026-11-12"
    assert rows[0]["tx_type"] == "expense"
    assert rows[0]["category"] == "restaurantes"
    assert float(rows[0]["amount"]) == pytest.approx(58.00)

    assert rows[1]["date"] == "2026-11-16"
    assert rows[1]["tx_type"] == "income"
    assert rows[1]["category"] == "salario"
    assert float(rows[1]["amount"]) == pytest.approx(350.00)

    assert rows[2]["tx_type"] == "expense"
    assert rows[2]["category"] == "alimentacion"

    assert rows[3]["tx_type"] == "expense"
    assert rows[3]["category"] == "transferencia"


def test_convert_columnas_cargo_abono_latin1_interbank(tmp_path: Path) -> None:
    raw_ibk = tmp_path / "interbank_latin1.csv"
    raw_ibk.write_bytes(
        (
            "Resumen de Cuenta\n"
            "Fecha;Descripción;Cargo;Abono\n"
            "01/11/2026;Clínica Internacional consulta;220.00;\n"
            "03/11/2026;Pago nómina mensual;;4200.00\n"
            "04/11/2026;Gasto misceláneo desconocido;35.50;\n"
        ).encode("latin-1")
    )

    out_csv = tmp_path / "ibk_normalized.csv"
    rc = convert_main(
        [
            "--input",
            str(raw_ibk),
            "--output",
            str(out_csv),
            "--bank",
            "interbank",
            "--account-id",
            "ibk_pen",
            "--account-name",
            "Interbank Sueldo",
            "--currency",
            "PEN",
            "--categories",
            str(CATEGORIES_YAML),
        ]
    )
    assert rc == 0

    _, rows = _read_normalized(out_csv)
    assert len(rows) == 3
    assert rows[0]["tx_type"] == "expense"
    assert rows[0]["category"] == "salud"
    assert float(rows[0]["amount"]) == pytest.approx(220.00)

    assert rows[1]["tx_type"] == "income"
    assert rows[1]["category"] == "salario"
    assert float(rows[1]["amount"]) == pytest.approx(4200.00)

    assert rows[2]["tx_type"] == "expense"
    assert rows[2]["category"] == "otros"


def test_integracion_directa_con_ingest_personal_en_sqlite(tmp_path: Path) -> None:
    bcp_norm = tmp_path / "bcp_normalized.csv"
    yape_norm = tmp_path / "yape_normalized.csv"
    personal_db = tmp_path / "personal.db"

    convert_bank_file(
        RAW_BCP,
        bcp_norm,
        bank="bcp",
        account_id="bcp_pen",
        account_name="Cuenta Sueldo BCP",
        currency="PEN",
        categories_path=CATEGORIES_YAML,
    )
    convert_bank_file(
        RAW_YAPE,
        yape_norm,
        bank="yape",
        account_id="yape_pen",
        account_name="Yape",
        currency="PEN",
        categories_path=CATEGORIES_YAML,
    )

    res1 = ingest_csv_files([bcp_norm, yape_norm], db_path=personal_db, policy_path=POLICY_YAML)
    assert res1 == {"files": 2, "inserted": 10, "duplicates": 0}

    # Segunda ingesta es 100% idempotente.
    res2 = ingest_csv_files([bcp_norm, yape_norm], db_path=personal_db, policy_path=POLICY_YAML)
    assert res2 == {"files": 2, "inserted": 0, "duplicates": 10}

    upsert_fx_reference(
        personal_db,
        [{"currency": "PEN", "rate_to_base": 0.27, "as_of_date": "2026-11-30"}],
        moneda_base="USD",
    )

    with connect_sqlite(personal_db, read_only=True) as conn:
        mode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
        assert mode == "delete"

        row = conn.execute(
            "SELECT ingresos_base, gastos_base, ahorro_neto_base FROM v_flujo_caja_mensual WHERE year_month = '2026-11'"
        ).fetchone()
        # Ingresos PEN = 5500 + 350 = 5850 PEN -> * 0.27 = 1579.5 USD
        # Gastos PEN = 285.40 + 145.60 + 1800 + 64 + 28.50 + 58 + 42.90 + 100 = 2524.40 PEN -> * 0.27 = 681.588 USD
        assert row["ingresos_base"] == pytest.approx(5850.0 * 0.27, rel=1e-4)
        assert row["gastos_base"] == pytest.approx(2524.40 * 0.27, rel=1e-4)
        assert row["ahorro_neto_base"] == pytest.approx((5850.0 - 2524.40) * 0.27, rel=1e-4)


def test_interbank_con_4_filas_resumen_e_ingesta_personal_db(tmp_path: Path) -> None:
    raw_ibk = tmp_path / "interbank_estado_cuenta.csv"
    raw_ibk.write_text(
        (
            "INTERBANK - ESTADO DE CUENTA\n"
            "Titular: JOSE PEREZ\n"
            "Cuenta Simple Soles: 200-3001234567\n"
            "Saldo Disponible: S/ 3,250.00 | Periodo: Noviembre 2026\n"
            "Fecha de operación;Movimiento;Cargo;Abono\n"
            "05/11/2026;ABONO PLANILLA MENSUAL;;S/ 4,800.00\n"
            "08/11/2026;PLIN ENVIO A MARIA;S/ 150.00;\n"
            "12/11/2026;TRANSFERENCIA INTERNA ENTRE CUENTAS;S/ 1,200.00;\n"
            "15/11/2026;PLAZA VEA SAN BORJA;S/ 1,050.50;\n"
        ),
        encoding="utf-8-sig",
    )

    out_csv = tmp_path / "interbank_normalized.csv"
    stats = convert_bank_file(
        raw_ibk,
        out_csv,
        bank="interbank",
        account_id="ibk_pen",
        account_name="Interbank Simple Soles",
        currency="PEN",
        is_liquid=1,
        categories_path=CATEGORIES_YAML,
    )
    assert stats["rows_written"] == 4

    headers, rows = _read_normalized(out_csv)
    assert headers == OUTPUT_COLUMNS
    assert rows[0]["date"] == "2026-11-05"
    assert rows[0]["tx_type"] == "income"
    assert rows[0]["category"] == "salario"
    assert float(rows[0]["amount"]) == pytest.approx(4800.00)

    assert rows[1]["tx_type"] == "expense"
    assert rows[1]["category"] == "transferencia"
    assert float(rows[1]["amount"]) == pytest.approx(150.00)

    assert rows[2]["tx_type"] == "transfer_out"
    assert rows[2]["category"] == "transferencia_interna"
    assert float(rows[2]["amount"]) == pytest.approx(1200.00)

    assert rows[3]["tx_type"] == "expense"
    assert rows[3]["category"] == "alimentacion"
    assert float(rows[3]["amount"]) == pytest.approx(1050.50)

    # Ingesta directa en personal.db e idempotencia.
    personal_db = tmp_path / "personal_ibk.db"
    res1 = ingest_csv_files([out_csv], db_path=personal_db, policy_path=POLICY_YAML)
    assert res1 == {"files": 1, "inserted": 4, "duplicates": 0}
    res2 = ingest_csv_files([out_csv], db_path=personal_db, policy_path=POLICY_YAML)
    assert res2 == {"files": 1, "inserted": 0, "duplicates": 4}


def test_interbank_monto_unico_usd_con_signo_y_comas_miles(tmp_path: Path) -> None:
    raw_ibk_usd = tmp_path / "interbank_usd.csv"
    raw_ibk_usd.write_text(
        (
            "INTERBANK PERU\n"
            "Cuenta Millonaria Dolares\n"
            "Moneda: USD\n"
            "Fecha reporte: 30/11/2026\n"
            "Fecha,Movimiento,Monto\n"
            "04/11/2026,DEPOSITO HONORARIOS CONSULTORIA,\"US$ 1,250.50\"\n"
            "10/11/2026,TRANSFERENCIA INTERNA AHORRO,\"US$ -1,100.00\"\n"
            "19/11/2026,PAGO CLINICA SAN PABLO,\"US$ -340.25\"\n"
        ),
        encoding="utf-8",
    )

    out_csv = tmp_path / "interbank_usd_normalized.csv"
    stats = convert_bank_file(
        raw_ibk_usd,
        out_csv,
        bank="interbank",
        account_id="ibk_usd",
        account_name="Interbank Dolares",
        currency="USD",
        categories_path=CATEGORIES_YAML,
    )
    assert stats["rows_written"] == 3

    _, rows = _read_normalized(out_csv)
    assert rows[0]["date"] == "2026-11-04"
    assert rows[0]["tx_type"] == "income"
    assert rows[0]["category"] == "salario"
    assert float(rows[0]["amount"]) == pytest.approx(1250.50)

    assert rows[1]["tx_type"] == "transfer_out"
    assert rows[1]["category"] == "transferencia_interna"
    assert float(rows[1]["amount"]) == pytest.approx(1100.00)

    assert rows[2]["tx_type"] == "expense"
    assert rows[2]["category"] == "salud"
    assert float(rows[2]["amount"]) == pytest.approx(340.25)

    personal_db = tmp_path / "personal_usd.db"
    res = ingest_csv_files([out_csv], db_path=personal_db, policy_path=POLICY_YAML)
    assert res == {"files": 1, "inserted": 3, "duplicates": 0}
