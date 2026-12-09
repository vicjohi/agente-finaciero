"""Ingesta idempotente de movimientos CSV en inbox/ hacia personal.db."""

from __future__ import annotations

import argparse
import csv
import hashlib
import sqlite3
from pathlib import Path
from typing import Any, Sequence

import yaml
from dotenv import load_dotenv

from src.db.schema import (
    connect_sqlite,
    init_personal_db,
    resolve_market_db_path,
    resolve_personal_db_path,
)

DEFAULT_INBOX_DIR = Path("/inbox")
DEFAULT_POLICY_PATH = Path("config/politica.yaml")


def _load_policy(policy_path: str | Path | None = None) -> dict[str, Any]:
    path = Path(policy_path or DEFAULT_POLICY_PATH)
    if not path.is_file():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _to_float(raw: Any, default: float = 0.0) -> float:
    if raw is None or str(raw).strip() == "":
        return default
    return float(raw)


def _to_int_flag(raw: Any, default: int = 0) -> int:
    if raw is None or str(raw).strip() == "":
        return default
    text = str(raw).strip().lower()
    if text in {"1", "true", "yes", "si", "sí"}:
        return 1
    if text in {"0", "false", "no"}:
        return 0
    return int(float(text))


def compute_tx_hash(row: dict[str, Any]) -> str:
    """Calcula un hash SHA-256 determinista para deduplicar movimientos."""
    parts = [
        str(row.get("date", "")).strip()[:10],
        str(row.get("account_id", "")).strip().lower(),
        str(row.get("tx_type", "")).strip().lower(),
        str(row.get("category", "")).strip().lower(),
        str(row.get("ticker", "")).strip().upper(),
        f"{_to_float(row.get('quantity')):.8f}",
        f"{_to_float(row.get('price')):.8f}",
        f"{_to_float(row.get('amount')):.6f}",
        f"{_to_float(row.get('fee')):.6f}",
        str(row.get("currency", "USD")).strip().upper(),
        str(row.get("description", "")).strip(),
    ]
    payload = "|".join(parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def upsert_fx_reference(
    db_path: str | Path | None,
    rates: list[dict[str, Any]],
    *,
    moneda_base: str = "USD",
) -> int:
    """Actualiza tasas FX de referencia en personal.db para las vistas multimoneda."""
    resolved_db = init_personal_db(db_path, moneda_base=moneda_base)
    if not rates:
        return 0

    base_ccy = moneda_base.strip().upper() or "USD"
    with connect_sqlite(resolved_db, read_only=False) as conn:
        conn.execute("DELETE FROM fx_reference WHERE moneda_base != ?", (base_ccy,))
        conn.execute(
            """
            INSERT OR IGNORE INTO fx_reference (currency, moneda_base, rate_to_base, as_of_date)
            VALUES (?, ?, 1.0, '1970-01-01')
            """,
            (base_ccy, base_ccy),
        )
        for item in rates:
            conn.execute(
                """
                INSERT INTO fx_reference (currency, moneda_base, rate_to_base, as_of_date)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(currency, moneda_base) DO UPDATE SET
                    rate_to_base = excluded.rate_to_base,
                    as_of_date = excluded.as_of_date
                """,
                (
                    str(item["currency"]).strip().upper(),
                    base_ccy,
                    float(item["rate_to_base"]),
                    str(item.get("as_of_date", "1970-01-01"))[:10],
                ),
            )
    return len(rates)


def rebuild_positions_and_cash(
    conn: sqlite3.Connection,
    policy: dict[str, Any] | None = None,
) -> None:
    """Recalcula posiciones y saldos de efectivo de forma determinista desde transactions."""
    etf_lookup: dict[str, dict[str, Any]] = {}
    for etf in (policy or {}).get("universo_etfs", []):
        etf_lookup[str(etf["ticker"]).upper()] = etf

    tx_rows = conn.execute(
        """
        SELECT date, account_id, tx_type, ticker, quantity, price, amount, fee, currency
        FROM transactions
        ORDER BY date ASC, id ASC
        """
    ).fetchall()

    cash_map: dict[tuple[str, str], tuple[float, str]] = {}
    pos_map: dict[tuple[str, str], dict[str, Any]] = {}

    for row in tx_rows:
        date_str = str(row["date"])[:10]
        account_id = str(row["account_id"])
        tx_type = str(row["tx_type"]).strip().lower()
        ticker = str(row["ticker"] or "").strip().upper()
        qty = float(row["quantity"] or 0.0)
        price = float(row["price"] or 0.0)
        amount = float(row["amount"] or 0.0)
        fee = float(row["fee"] or 0.0)
        currency = str(row["currency"] or "USD").strip().upper()

        cash_key = (account_id, currency)
        prev_balance, _ = cash_map.get(cash_key, (0.0, date_str))

        if tx_type in {"deposit", "income", "dividend", "transfer_in"}:
            delta_cash = abs(amount) - abs(fee)
        elif tx_type in {"expense", "withdrawal", "transfer_out"}:
            delta_cash = -abs(amount) - abs(fee)
        elif tx_type == "buy":
            trade_val = abs(amount) if abs(amount) > 0 else abs(qty * price)
            delta_cash = -trade_val - abs(fee)
        elif tx_type == "sell":
            trade_val = abs(amount) if abs(amount) > 0 else abs(qty * price)
            delta_cash = trade_val - abs(fee)
        else:
            raise ValueError(f"tx_type desconocido en transactions: '{tx_type}'")

        cash_map[cash_key] = (prev_balance + delta_cash, date_str)

        if ticker and tx_type in {"buy", "sell"} and qty > 0:
            pos_key = (account_id, ticker)
            pos = pos_map.setdefault(
                pos_key,
                {
                    "quantity": 0.0,
                    "total_cost": 0.0,
                    "market_price": price,
                    "currency": currency,
                    "as_of_date": date_str,
                },
            )
            unit_price = price if price > 0 else (abs(amount) / qty if qty > 0 else 0.0)
            if tx_type == "buy":
                pos["quantity"] += qty
                pos["total_cost"] += qty * unit_price + abs(fee)
            else:
                if pos["quantity"] > 0:
                    avg = pos["total_cost"] / pos["quantity"]
                    sold = min(qty, pos["quantity"])
                    pos["quantity"] -= sold
                    pos["total_cost"] = max(0.0, pos["total_cost"] - sold * avg)
            if unit_price > 0:
                pos["market_price"] = unit_price
            pos["currency"] = currency
            pos["as_of_date"] = date_str

    conn.execute("DELETE FROM cash_balances;")
    for (account_id, currency), (balance, as_of_date) in sorted(cash_map.items()):
        conn.execute(
            """
            INSERT INTO cash_balances (account_id, currency, balance, as_of_date)
            VALUES (?, ?, ?, ?)
            """,
            (account_id, currency, round(balance, 6), as_of_date),
        )

    conn.execute("DELETE FROM positions;")
    for (account_id, ticker), pos in sorted(pos_map.items()):
        qty = pos["quantity"]
        if qty <= 1e-12:
            continue
        meta = etf_lookup.get(ticker, {})
        bloque = str(meta.get("bloque", "nucleo"))
        ter = float(meta.get("ter", 0.0))
        avg_cost = pos["total_cost"] / qty if qty > 0 else 0.0
        conn.execute(
            """
            INSERT INTO positions (
                account_id, ticker, bloque, quantity, avg_cost,
                market_price, currency, ter, as_of_date
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                account_id,
                ticker,
                bloque,
                round(qty, 8),
                round(avg_cost, 6),
                round(pos["market_price"], 6),
                pos["currency"],
                ter,
                pos["as_of_date"],
            ),
        )


def _read_csv_rows(csv_path: Path) -> list[dict[str, Any]]:
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        return [dict(row) for row in reader]


def ingest_csv_files(
    csv_paths: list[Path],
    *,
    db_path: str | Path | None = None,
    policy_path: str | Path | None = None,
    dry_run: bool = False,
    rebuild_state: bool = True,
    market_db: str | Path | None = None,
) -> dict[str, int]:
    """Ingiere CSVs de movimientos en personal.db con deduplicación por tx_hash."""
    load_dotenv()
    policy = _load_policy(policy_path)
    moneda_base = str(policy.get("moneda_base", "USD")).upper()
    resolved_db = resolve_personal_db_path(db_path)

    valid_files = [Path(p) for p in csv_paths if Path(p).is_file()]
    stats = {"files": len(valid_files), "inserted": 0, "duplicates": 0}
    if not valid_files:
        if not dry_run:
            init_personal_db(resolved_db, moneda_base=moneda_base)
        return stats

    if dry_run:
        existing_hashes: set[str] = set()
        if resolved_db.exists():
            with connect_sqlite(resolved_db, read_only=True) as conn:
                rows = conn.execute("SELECT tx_hash FROM transactions").fetchall()
                existing_hashes = {str(r["tx_hash"]) for r in rows}
        seen_in_batch: set[str] = set()
        for path in valid_files:
            file_counts: dict[str, int] = {}
            for row in _read_csv_rows(path):
                account_id = str(row.get("account_id", "")).strip()
                if not account_id:
                    raise ValueError(f"Fila sin account_id en {path}")
                base_hash = compute_tx_hash(row)
                occ = file_counts.get(base_hash, 0) + 1
                file_counts[base_hash] = occ
                tx_hash = (
                    base_hash
                    if occ == 1
                    else hashlib.sha256(f"{base_hash}#{occ}".encode("utf-8")).hexdigest()
                )
                if tx_hash in existing_hashes or tx_hash in seen_in_batch:
                    stats["duplicates"] += 1
                else:
                    seen_in_batch.add(tx_hash)
                    stats["inserted"] += 1
        return stats

    init_personal_db(resolved_db, moneda_base=moneda_base)
    with connect_sqlite(resolved_db, read_only=False) as conn:
        for path in valid_files:
            file_counts: dict[str, int] = {}
            for row in _read_csv_rows(path):
                account_id = str(row.get("account_id", "")).strip()
                if not account_id:
                    raise ValueError(f"Fila sin account_id en {path}")

                currency = str(row.get("currency", moneda_base)).strip().upper() or moneda_base
                account_name = str(row.get("account_name") or account_id).strip()
                account_type = str(row.get("account_type") or "checking").strip().lower()
                is_liquid = _to_int_flag(
                    row.get("is_liquid"),
                    default=1 if account_type in {"checking", "savings", "cash"} else 0,
                )

                conn.execute(
                    """
                    INSERT OR IGNORE INTO accounts (
                        account_id, name, account_type, currency, is_liquid
                    )
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (account_id, account_name, account_type, currency, is_liquid),
                )

                base_hash = compute_tx_hash(row)
                occ = file_counts.get(base_hash, 0) + 1
                file_counts[base_hash] = occ
                tx_hash = (
                    base_hash
                    if occ == 1
                    else hashlib.sha256(f"{base_hash}#{occ}".encode("utf-8")).hexdigest()
                )
                cursor = conn.execute(
                    """
                    INSERT OR IGNORE INTO transactions (
                        tx_hash, date, account_id, tx_type, category, ticker,
                        quantity, price, amount, fee, currency, description, source_file
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        tx_hash,
                        str(row.get("date", "")).strip()[:10],
                        account_id,
                        str(row.get("tx_type", "")).strip().lower(),
                        str(row.get("category", "")).strip(),
                        str(row.get("ticker", "")).strip().upper(),
                        _to_float(row.get("quantity")),
                        _to_float(row.get("price")),
                        _to_float(row.get("amount")),
                        _to_float(row.get("fee")),
                        currency,
                        str(row.get("description", "")).strip(),
                        path.name,
                    ),
                )
                if cursor.rowcount == 1:
                    stats["inserted"] += 1
                else:
                    stats["duplicates"] += 1

        if rebuild_state:
            rebuild_positions_and_cash(conn, policy=policy)

    if not dry_run and rebuild_state and market_db is not None:
        resolved_market = Path(market_db)
        if resolved_market.is_file():
            from src.jobs.refresh_fx import mark_positions_to_market, refresh_fx_reference

            refresh_fx_reference(resolved_db, resolved_market, policy=policy)
            mark_positions_to_market(resolved_db, resolved_market)

    return stats


def collect_csv_files(inbox_dir: str | Path | None = None) -> list[Path]:
    resolved_inbox = Path(inbox_dir or DEFAULT_INBOX_DIR)
    if not resolved_inbox.is_dir():
        return []
    return sorted(
        p
        for p in resolved_inbox.rglob("*.csv")
        if p.is_file() and "raw" not in p.relative_to(resolved_inbox).parts
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ingiere CSVs de inbox/ en personal.db de forma idempotente."
    )
    parser.add_argument(
        "--inbox",
        default=str(DEFAULT_INBOX_DIR),
        help="Directorio inbox con extractos CSV.",
    )
    parser.add_argument("--db", default=None, help="Ruta a personal.db.")
    parser.add_argument("--market-db", default=None, help="Ruta opcional a market.db (:ro) para refresh_fx y mark-to-market.")
    parser.add_argument(
        "--policy",
        default=str(DEFAULT_POLICY_PATH),
        help="Ruta a config/politica.yaml.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Simula la ingesta sin modificar personal.db.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    csv_files = collect_csv_files(args.inbox)
    resolved_market = resolve_market_db_path(args.market_db)
    market_arg = resolved_market if resolved_market.is_file() else None
    stats = ingest_csv_files(
        csv_files,
        db_path=args.db,
        policy_path=args.policy,
        dry_run=args.dry_run,
        market_db=market_arg,
    )
    if not args.dry_run and csv_files == [] and market_arg is not None:
        from src.jobs.refresh_fx import mark_positions_to_market, refresh_fx_reference

        refresh_fx_reference(args.db, market_arg, policy_path=args.policy)
        mark_positions_to_market(args.db, market_arg)
    print(
        "[ingest-personal] "
        f"files={stats['files']} inserted={stats['inserted']} "
        f"duplicates={stats['duplicates']} dry_run={args.dry_run}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
