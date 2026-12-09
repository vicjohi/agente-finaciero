"""Conversor modular de extractos bancarios de Perú al formato de ingest_personal.py."""

from __future__ import annotations

import argparse
import csv
import io
import re
import unicodedata
from datetime import date, datetime
from pathlib import Path
from typing import Any, Sequence

import yaml

OUTPUT_COLUMNS = [
    "date",
    "account_id",
    "account_name",
    "account_type",
    "is_liquid",
    "tx_type",
    "category",
    "ticker",
    "quantity",
    "price",
    "amount",
    "fee",
    "currency",
    "description",
]

DEFAULT_CATEGORIES_PATH = Path("config/categorias_bancos.yaml")
DEFAULT_INBOX_DIR = Path("/inbox")

BANK_PROFILES: dict[str, dict[str, list[str]]] = {
    "bcp": {
        "date_cols": ["fecha", "fecha de operacion", "fecha operacion", "fecha proceso", "f. operacion"],
        "desc_cols": ["descripcion", "descripcion operacion", "glosa", "detalle", "concepto", "movimiento"],
        "amount_cols": ["monto", "importe", "monto (s/)", "monto (us$)", "monto s/", "monto usd"],
        "debit_cols": ["cargo", "debito", "retiro", "egreso"],
        "credit_cols": ["abono", "credito", "deposito", "ingreso"],
        "type_cols": ["tipo", "tipo de movimiento", "tipo operacion"],
    },
    "yape": {
        "date_cols": ["fecha de operacion", "fecha y hora", "fecha", "fecha de transaccion"],
        "desc_cols": ["detalle", "mensaje", "descripcion", "origen / destino", "destino", "origen", "nombre"],
        "amount_cols": ["monto", "importe", "monto (s/)"],
        "debit_cols": ["cargo", "egreso"],
        "credit_cols": ["abono", "ingreso"],
        "type_cols": ["tipo de transaccion", "tipo de operacion", "tipo", "operacion"],
    },
    "interbank": {
        "date_cols": [
            "fecha",
            "fecha de operacion",
            "fecha operacion",
            "fecha de proceso",
            "fecha de movimiento",
        ],
        "desc_cols": ["descripcion", "movimiento", "detalle", "glosa", "concepto"],
        "amount_cols": [
            "monto",
            "importe",
            "monto (s/)",
            "monto (us$)",
            "monto s/",
            "monto usd",
        ],
        "debit_cols": ["cargo", "cargos", "cargo (s/)", "cargo (us$)", "debito", "retiro"],
        "credit_cols": ["abono", "abonos", "abono (s/)", "abono (us$)", "credito", "deposito"],
        "type_cols": ["tipo", "tipo de movimiento", "tipo de operacion"],
    },
    "bbva": {
        "date_cols": ["f. operacion", "fecha operacion", "fecha", "f. valor", "fecha valor"],
        "desc_cols": ["concepto", "descripcion", "detalle", "glosa"],
        "amount_cols": ["importe", "monto"],
        "debit_cols": ["cargo", "debe", "debito"],
        "credit_cols": ["abono", "haber", "credito"],
        "type_cols": ["tipo", "tipo movimiento"],
    },
    "generic": {
        "date_cols": [
            "fecha",
            "fecha de operacion",
            "fecha operacion",
            "fecha de transaccion",
            "f. operacion",
            "date",
        ],
        "desc_cols": [
            "descripcion",
            "detalle",
            "concepto",
            "glosa",
            "mensaje",
            "movimiento",
            "description",
        ],
        "amount_cols": ["monto", "importe", "amount", "valor"],
        "debit_cols": ["cargo", "cargos", "debito", "egreso", "retiro", "debe"],
        "credit_cols": ["abono", "abonos", "credito", "ingreso", "deposito", "haber"],
        "type_cols": ["tipo de transaccion", "tipo de operacion", "tipo", "tx_type"],
    },
}

_EXPENSE_TYPE_HINTS = (
    "pagaste",
    "envi",
    "cargo",
    "pago",
    "compra",
    "egreso",
    "retiro",
    "debito",
    "expense",
)
_INCOME_TYPE_HINTS = (
    "te pagaron",
    "recib",
    "abono",
    "ingreso",
    "deposito",
    "credito",
    "income",
    "devolucion",
)


def _normalize_text(raw: Any) -> str:
    text = "" if raw is None else str(raw).strip().lower()
    decomposed = unicodedata.normalize("NFKD", text)
    without_accents = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", without_accents).strip()


def load_category_rules(
    categories_path: str | Path | None = None,
) -> tuple[dict[str, list[str]], str]:
    """Carga las reglas por palabras clave desde config/categorias_bancos.yaml."""
    path = Path(categories_path or DEFAULT_CATEGORIES_PATH)
    if not path.is_file():
        return {}, "otros"
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    default_cat = str(data.get("default_category", "otros")).strip().lower() or "otros"
    raw_cats = data.get("categorias") or {}
    rules: dict[str, list[str]] = {}
    for cat, keywords in raw_cats.items():
        cat_name = str(cat).strip().lower()
        rules[cat_name] = [_normalize_text(kw) for kw in (keywords or []) if _normalize_text(kw)]
    return rules, default_cat


def categorize_description(
    description: str,
    rules: dict[str, list[str]],
    default_category: str = "otros",
) -> str:
    """Asigna una categoría determinista por palabras clave (sin distinguir tildes/mayúsculas)."""
    norm_desc = _normalize_text(description)
    if not norm_desc:
        return default_category

    # Evaluar primero categorías específicas y dejar transferencia/otros al final.
    ordered_cats = [c for c in rules if c not in {"transferencia", default_category}]
    if "transferencia" in rules:
        ordered_cats.append("transferencia")
    if default_category in rules:
        ordered_cats.append(default_category)

    for cat in ordered_cats:
        for kw in rules.get(cat, []):
            if kw in norm_desc:
                return cat
    return default_category


def parse_date_to_iso(raw: Any) -> str:
    """Convierte fechas peruanas (DD/MM/YYYY, con o sin hora) o ISO a YYYY-MM-DD."""
    if isinstance(raw, datetime):
        return raw.strftime("%Y-%m-%d")
    if isinstance(raw, date):
        return raw.strftime("%Y-%m-%d")

    text = "" if raw is None else str(raw).strip()
    if not text:
        raise ValueError("Fecha vacía en fila del extracto bancario.")

    # Si trae hora separada por espacio o 'T', tomar el componente de fecha primero si calza.
    candidates = [text]
    if " " in text:
        candidates.append(text.split(" ", 1)[0].strip())
    if "T" in text:
        candidates.append(text.split("T", 1)[0].strip())

    formats = (
        "%d/%m/%Y",
        "%d/%m/%Y %H:%M:%S",
        "%d/%m/%Y %H:%M",
        "%d-%m-%Y",
        "%d-%m-%Y %H:%M:%S",
        "%d/%m/%y",
        "%d-%m-%y",
        "%Y-%m-%d",
        "%Y/%m/%d",
    )
    for cand in candidates:
        for fmt in formats:
            try:
                return datetime.strptime(cand, fmt).strftime("%Y-%m-%d")
            except ValueError:
                continue

    raise ValueError(f"Formato de fecha no reconocido: '{text}'")


def parse_amount(raw: Any) -> float | None:
    """Convierte cadenas de monto ('S/ -1,234.50', '(45,20)', etc.) a float."""
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return float(raw)

    text = str(raw).strip()
    if not text or text in {"-", "--", "N/A", "nan"}:
        return None

    negative = False
    if text.startswith("(") and text.endswith(")"):
        negative = True
        text = text[1:-1].strip()

    cleaned = re.sub(r"(?i)(?:us\$|s/\.|s/|\bpen\b|\busd\b|\$)", "", text)
    cleaned = cleaned.replace(" ", "").strip()
    if not cleaned:
        return None

    if cleaned.startswith("-"):
        negative = True
        cleaned = cleaned[1:]
    elif cleaned.startswith("+"):
        cleaned = cleaned[1:]

    if "," in cleaned and "." in cleaned:
        if cleaned.rfind(",") > cleaned.rfind("."):
            # Formato europeo/latino: 1.234,56
            cleaned = cleaned.replace(".", "").replace(",", ".")
        else:
            # Formato US: 1,234.56
            cleaned = cleaned.replace(",", "")
    elif "," in cleaned:
        parts = cleaned.split(",")
        if len(parts) == 2 and len(parts[1]) in {1, 2}:
            cleaned = f"{parts[0]}.{parts[1]}"
        else:
            cleaned = cleaned.replace(",", "")

    val = float(cleaned)
    return -abs(val) if negative else val


def _decode_csv_text(path: Path) -> str:
    raw_bytes = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return raw_bytes.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("latin-1", errors="replace")


def _detect_delimiter(lines: list[str]) -> str:
    sample = "\n".join(lines[:15])
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        return dialect.delimiter
    except csv.Error:
        semi_count = sum(line.count(";") for line in lines[:10])
        comma_count = sum(line.count(",") for line in lines[:10])
        return ";" if semi_count > comma_count else ","


def _is_header_row(cells: list[str], profile: dict[str, list[str]]) -> bool:
    """Verifica si una fila contiene columnas válidas de fecha y descripción."""
    clean_cells = [c.strip() for c in cells if c and c.strip()]
    if len(clean_cells) < 2:
        return False
    has_date = _find_column(clean_cells, profile["date_cols"]) is not None
    has_desc = _find_column(clean_cells, profile["desc_cols"]) is not None
    return has_date and has_desc


def _read_csv_records(path: Path, profile: dict[str, list[str]]) -> list[dict[str, Any]]:
    content = _decode_csv_text(path)
    non_empty = [ln for ln in content.splitlines() if ln.strip()]
    if not non_empty:
        return []

    header_idx: int | None = None
    delimiter: str | None = None

    # Escanear filas iniciales para saltar resúmenes bancarios y detectar delimitador real.
    for idx, line in enumerate(non_empty[:30]):
        for cand_delim in (";", ",", "\t"):
            parsed = next(csv.reader([line], delimiter=cand_delim))
            if _is_header_row(parsed, profile):
                header_idx = idx
                delimiter = cand_delim
                break
        if header_idx is not None:
            break

    if header_idx is None or delimiter is None:
        header_idx = 0
        delimiter = _detect_delimiter(non_empty)

    sliced_text = "\n".join(non_empty[header_idx:])
    reader = csv.DictReader(io.StringIO(sliced_text), delimiter=delimiter)
    return [dict(row) for row in reader]


def _read_xlsx_records(path: Path, profile: dict[str, list[str]]) -> list[dict[str, Any]]:
    try:
        import openpyxl
    except ImportError as exc:
        raise RuntimeError(
            "Para leer archivos .xlsx se requiere 'openpyxl' instalado. "
            "Exporta el extracto bancario a .csv o agrégalo al entorno."
        ) from exc

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb.active
    raw_rows = list(ws.iter_rows(values_only=True))
    wb.close()
    if not raw_rows:
        return []

    header_idx = 0
    for idx, row in enumerate(raw_rows[:30]):
        cells = ["" if c is None else str(c).strip() for c in row]
        if _is_header_row(cells, profile):
            header_idx = idx
            break

    headers = [str(c).strip() if c is not None else f"col_{i}" for i, c in enumerate(raw_rows[header_idx])]
    records: list[dict[str, Any]] = []
    for row in raw_rows[header_idx + 1 :]:
        if all(c is None or str(c).strip() == "" for c in row):
            continue
        records.append({headers[i]: row[i] if i < len(row) else None for i in range(len(headers))})
    return records


def _find_column(headers: list[str], candidates: list[str]) -> str | None:
    norm_map = {_normalize_text(h): h for h in headers if h}
    for alias in candidates:
        norm_alias = _normalize_text(alias)
        if norm_alias in norm_map:
            return norm_map[norm_alias]
    # Coincidencia parcial segura si el banco añade moneda o paréntesis al encabezado.
    for norm_h, orig_h in norm_map.items():
        for alias in candidates:
            norm_alias = _normalize_text(alias)
            if norm_alias and norm_alias in norm_h:
                return orig_h
    return None


def _build_description(
    row: dict[str, Any],
    desc_col: str | None,
    headers: list[str],
    bank: str,
) -> str:
    parts: list[str] = []
    if desc_col and row.get(desc_col) is not None:
        val = str(row[desc_col]).strip()
        if val:
            parts.append(val)

    # En Yape muchas veces vienen columnas separadas de Origen / Destino / Mensaje.
    if bank == "yape":
        for extra_alias in ("origen", "destino", "mensaje", "detalle"):
            col = _find_column(headers, [extra_alias])
            if col and col != desc_col and row.get(col) is not None:
                extra_val = str(row[col]).strip()
                if extra_val and extra_val not in parts:
                    parts.append(extra_val)

    return " - ".join(parts).strip() or f"Movimiento {bank.upper()}"


def _infer_tx_type_and_amount(
    row: dict[str, Any],
    *,
    amount_col: str | None,
    debit_col: str | None,
    credit_col: str | None,
    type_col: str | None,
) -> tuple[str, float] | None:
    if debit_col or credit_col:
        debit_val = parse_amount(row.get(debit_col)) if debit_col else None
        credit_val = parse_amount(row.get(credit_col)) if credit_col else None
        if credit_val is not None and abs(credit_val) > 0:
            return "income", round(abs(credit_val), 2)
        if debit_val is not None and abs(debit_val) > 0:
            return "expense", round(abs(debit_val), 2)
        return None

    if amount_col is None:
        raise ValueError("No se encontró columna de monto ni columnas cargo/abono.")

    raw_val = parse_amount(row.get(amount_col))
    if raw_val is None or abs(raw_val) == 0:
        return None

    type_hint = _normalize_text(row.get(type_col)) if type_col else ""
    if raw_val < 0:
        return "expense", round(abs(raw_val), 2)

    if type_hint:
        if any(hint in type_hint for hint in _EXPENSE_TYPE_HINTS):
            return "expense", round(abs(raw_val), 2)
        if any(hint in type_hint for hint in _INCOME_TYPE_HINTS):
            return "income", round(abs(raw_val), 2)

    return "income", round(abs(raw_val), 2)


def convert_bank_file(
    input_path: str | Path,
    output_path: str | Path | None = None,
    *,
    bank: str = "generic",
    account_id: str | None = None,
    account_name: str | None = None,
    account_type: str = "checking",
    currency: str = "PEN",
    is_liquid: int = 1,
    categories_path: str | Path | None = None,
    opening_balance: float | None = None,
    opening_date: str | None = None,
) -> dict[str, Any]:
    """Convierte un extracto bancario crudo (.csv/.xlsx) al formato exacto de ingest_personal.py."""
    in_path = Path(input_path)
    if not in_path.is_file():
        raise FileNotFoundError(f"No existe el archivo de entrada: {in_path}")

    bank_key = bank.strip().lower()
    if bank_key not in BANK_PROFILES:
        raise ValueError(
            f"Perfil bancario no soportado: '{bank}'. "
            f"Opciones válidas: {', '.join(sorted(BANK_PROFILES))}."
        )
    profile = BANK_PROFILES[bank_key]

    ext = in_path.suffix.lower()
    if ext in {".xlsx", ".xlsm"}:
        raw_records = _read_xlsx_records(in_path, profile)
    elif ext == ".csv":
        raw_records = _read_csv_records(in_path, profile)
    else:
        raise ValueError(f"Extensión no soportada '{in_path.suffix}'. Usa .csv o .xlsx.")

    resolved_out = (
        Path(output_path)
        if output_path is not None
        else DEFAULT_INBOX_DIR / f"{in_path.stem}_normalized.csv"
    )
    resolved_account_id = (account_id or f"{bank_key}_{currency.lower()}").strip()
    resolved_account_name = (account_name or resolved_account_id).strip()
    resolved_currency = currency.strip().upper()
    resolved_liquid = 1 if int(is_liquid) else 0

    rules, default_cat = load_category_rules(categories_path)

    normalized_rows: list[dict[str, Any]] = []
    skipped = 0

    if raw_records:
        headers = list(raw_records[0].keys())
        date_col = _find_column(headers, profile["date_cols"])
        desc_col = _find_column(headers, profile["desc_cols"])
        amount_col = _find_column(headers, profile["amount_cols"])
        debit_col = _find_column(headers, profile["debit_cols"])
        credit_col = _find_column(headers, profile["credit_cols"])
        type_col = _find_column(headers, profile["type_cols"])

        if date_col is None:
            raise ValueError(
                f"No se pudo detectar la columna de fecha para perfil '{bank_key}' en {headers}."
            )
        if amount_col is None and not (debit_col or credit_col):
            raise ValueError(
                f"No se pudo detectar columna de monto ni cargo/abono para '{bank_key}' en {headers}."
            )

        for row in raw_records:
            raw_date = row.get(date_col)
            if raw_date is None or str(raw_date).strip() == "":
                skipped += 1
                continue

            parsed_tx = _infer_tx_type_and_amount(
                row,
                amount_col=amount_col,
                debit_col=debit_col,
                credit_col=credit_col,
                type_col=type_col,
            )
            if parsed_tx is None:
                skipped += 1
                continue

            tx_type, amount_val = parsed_tx
            iso_date = parse_date_to_iso(raw_date)
            desc = _build_description(row, desc_col, headers, bank_key)
            category = categorize_description(desc, rules, default_category=default_cat)
            if category == "transferencia_interna":
                tx_type = "transfer_in" if tx_type == "income" else "transfer_out"

            normalized_rows.append(
                {
                    "date": iso_date,
                    "account_id": resolved_account_id,
                    "account_name": resolved_account_name,
                    "account_type": account_type.strip().lower(),
                    "is_liquid": resolved_liquid,
                    "tx_type": tx_type,
                    "category": category,
                    "ticker": "",
                    "quantity": 0,
                    "price": 0,
                    "amount": amount_val,
                    "fee": 0,
                    "currency": resolved_currency,
                    "description": desc,
                }
            )

    if opening_balance is not None:
        bal_val = abs(float(opening_balance))
        if bal_val > 0:
            if opening_date:
                resolved_open_dt = parse_date_to_iso(opening_date)
            elif normalized_rows:
                resolved_open_dt = min(str(r["date"]) for r in normalized_rows)
            else:
                raise ValueError("Se requiere --opening-date cuando el extracto no tiene filas.")
            normalized_rows.insert(
                0,
                {
                    "date": resolved_open_dt,
                    "account_id": resolved_account_id,
                    "account_name": resolved_account_name,
                    "account_type": account_type.strip().lower(),
                    "is_liquid": resolved_liquid,
                    "tx_type": "deposit",
                    "category": "saldo_inicial",
                    "ticker": "",
                    "quantity": 0,
                    "price": 0,
                    "amount": round(bal_val, 2),
                    "fee": 0,
                    "currency": resolved_currency,
                    "description": "Saldo inicial declarado",
                },
            )

    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    with resolved_out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(normalized_rows)

    return {
        "input": str(in_path),
        "output": str(resolved_out),
        "bank": bank_key,
        "rows_written": len(normalized_rows),
        "rows_skipped": skipped,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convierte extractos bancarios de Perú al CSV estándar de ingest_personal.py."
    )
    parser.add_argument("--input", required=True, help="Ruta al archivo crudo (.csv o .xlsx).")
    parser.add_argument(
        "--output",
        default=None,
        help="Ruta de salida CSV (por defecto /inbox/<nombre>_normalized.csv).",
    )
    parser.add_argument(
        "--bank",
        default="generic",
        choices=sorted(BANK_PROFILES.keys()),
        help="Perfil de banco/billetera.",
    )
    parser.add_argument("--account-id", default=None, help="Identificador único de la cuenta.")
    parser.add_argument("--account-name", default=None, help="Nombre legible de la cuenta.")
    parser.add_argument("--account-type", default="checking", help="Tipo de cuenta (checking/savings).")
    parser.add_argument("--currency", default="PEN", choices=["PEN", "USD"], help="Moneda (PEN o USD).")
    parser.add_argument("--is-liquid", type=int, default=1, choices=[0, 1], help="1 si es líquida, 0 si no.")
    parser.add_argument(
        "--categories",
        default=str(DEFAULT_CATEGORIES_PATH),
        help="Ruta a config/categorias_bancos.yaml.",
    )
    parser.add_argument("--opening-balance", type=float, default=None, help="Saldo inicial opcional.")
    parser.add_argument("--opening-date", default=None, help="Fecha YYYY-MM-DD para saldo inicial.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    stats = convert_bank_file(
        args.input,
        args.output,
        bank=args.bank,
        account_id=args.account_id,
        account_name=args.account_name,
        account_type=args.account_type,
        currency=args.currency,
        is_liquid=args.is_liquid,
        categories_path=args.categories,
        opening_balance=args.opening_balance,
        opening_date=args.opening_date,
    )
    print(
        "[convert-bank] "
        f"bank={stats['bank']} rows={stats['rows_written']} "
        f"skipped={stats['rows_skipped']} output={stats['output']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
