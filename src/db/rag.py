"""Almacén vectorial local en LanceDB con carga diferida y modo offline."""

from __future__ import annotations

import hashlib
import os
import re
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from dotenv import load_dotenv

DEFAULT_LANCEDB_PATH = "/data/state/lancedb"
DEFAULT_HF_HOME = "/hf"
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-m3"
DEFAULT_TABLE_NAME = "documents"
SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf"}

_PDF_STREAM_RE = re.compile(rb"stream\r?\n(.*?)\r?\n?endstream", re.DOTALL)
_PDF_BT_BLOCK_RE = re.compile(rb"BT(.*?)ET", re.DOTALL)
_PDF_LITERAL_RE = re.compile(rb"\((?:\\.|[^\\()])*\)")
_SAFE_CATEGORY_RE = re.compile(r"^[a-zA-Z0-9_-]+$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class TextEmbedder(Protocol):
    """Interfaz mínima para generar embeddings de textos."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        ...


class LocalEmbeddingModel:
    """Cargador diferido de embeddings desde HF_HOME con HF_HUB_OFFLINE=1."""

    def __init__(
        self,
        model_name: str | None = None,
        hf_home: str | Path | None = None,
    ) -> None:
        self.model_name = model_name or os.getenv("EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL
        self.hf_home = Path(hf_home or os.getenv("HF_HOME") or DEFAULT_HF_HOME)
        self._model: Any = None

    def _ensure_loaded(self) -> Any:
        if self._model is None:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(
                self.model_name,
                cache_folder=str(self.hf_home),
                local_files_only=True,
            )
        return self._model

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._ensure_loaded()
        vectors = model.encode(texts, normalize_embeddings=True)
        return [list(map(float, vec)) for vec in vectors]


def _decode_pdf_literal(raw_literal: bytes) -> str:
    inner = raw_literal[1:-1]
    out = bytearray()
    i = 0
    while i < len(inner):
        byte = inner[i]
        if byte == 0x5C and i + 1 < len(inner):  # backslash
            nxt = inner[i + 1]
            escapes = {
                ord("n"): ord("\n"),
                ord("r"): ord("\r"),
                ord("t"): ord("\t"),
                ord("b"): ord("\b"),
                ord("f"): ord("\f"),
                ord("("): ord("("),
                ord(")"): ord(")"),
                ord("\\"): ord("\\"),
            }
            if nxt in escapes:
                out.append(escapes[nxt])
                i += 2
                continue
            if 0x30 <= nxt <= 0x37:  # octal \ddd
                oct_digits = inner[i + 1 : i + 4]
                m = re.match(rb"[0-7]{1,3}", oct_digits)
                if m:
                    out.append(int(m.group(0), 8) & 0xFF)
                    i += 1 + len(m.group(0))
                    continue
        out.append(byte)
        i += 1
    return out.decode("utf-8", errors="replace")


def extract_text_from_pdf(path: Path) -> str:
    """Extrae texto de un PDF sin dependencias externas adicionales."""
    data = path.read_bytes()
    candidate_streams: list[bytes] = []

    for match in _PDF_STREAM_RE.finditer(data):
        raw_stream = match.group(1)
        try:
            candidate_streams.append(zlib.decompress(raw_stream))
        except zlib.error:
            candidate_streams.append(raw_stream)

    if not candidate_streams:
        candidate_streams.append(data)

    extracted_parts: list[str] = []
    for stream_bytes in candidate_streams:
        blocks = _PDF_BT_BLOCK_RE.findall(stream_bytes) or [stream_bytes]
        for block in blocks:
            tokens = [_decode_pdf_literal(lit) for lit in _PDF_LITERAL_RE.findall(block)]
            line = " ".join(tok.strip() for tok in tokens if tok.strip())
            if line:
                extracted_parts.append(line)

    return re.sub(r"[ \t]+", " ", "\n".join(extracted_parts)).strip()


def read_document_text(path: Path) -> str:
    """Lee el texto plano de archivos .md, .txt o .pdf."""
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Extensión no soportada para RAG: {path.suffix}")

    if ext == ".pdf":
        return extract_text_from_pdf(path)

    raw = path.read_bytes()
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def compute_content_hash(text: str) -> str:
    """Calcula un hash SHA-256 determinista del contenido normalizado."""
    normalized = "\n".join(line.rstrip() for line in text.strip().splitlines())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def chunk_text(
    text: str,
    *,
    chunk_size: int = 800,
    overlap: int = 120,
) -> list[str]:
    """Divide el texto en fragmentos limpios respetando párrafos y solapamiento."""
    if chunk_size <= 0:
        raise ValueError("chunk_size debe ser positivo")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap debe ser >= 0 y menor que chunk_size")

    cleaned = text.strip()
    if not cleaned:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
    chunks: list[str] = []
    current = ""

    def _split_long_paragraph(paragraph: str) -> list[str]:
        parts: list[str] = []
        step = chunk_size - overlap
        start = 0
        while start < len(paragraph):
            end = min(len(paragraph), start + chunk_size)
            piece = paragraph[start:end].strip()
            if piece:
                parts.append(piece)
            if end >= len(paragraph):
                break
            start += step
        return parts

    for para in paragraphs:
        if len(para) > chunk_size:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_split_long_paragraph(para))
            continue

        candidate = f"{current}\n\n{para}" if current else para
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
                tail = current[-overlap:].strip() if overlap > 0 else ""
                combined = f"{tail}\n\n{para}".strip() if tail else para
                current = combined if len(combined) <= chunk_size else para
            else:
                current = para

    if current:
        chunks.append(current)

    return [c for c in chunks if c]


def _infer_category(path: Path) -> str:
    lower = path.name.lower()
    if "politica" in lower:
        return "politica"
    if "fiscal" in lower or "tax" in lower:
        return "fiscal"
    if "factsheet" in lower or "etf" in lower:
        return "factsheet"
    return "documento"


def _infer_sensitivity(path: Path) -> str:
    parts_lower = {p.lower() for p in path.resolve().parts}
    return "private" if "inbox" in parts_lower else "public"


def _is_private_record(row: dict[str, Any]) -> bool:
    sens = str(row.get("sensitivity") or "").strip().lower()
    if sens == "private":
        return True
    src = str(row.get("source") or "").replace("\\", "/").lower()
    return "/inbox/" in src or src.startswith("inbox/")


def _resolve_lancedb_path(lancedb_path: str | Path | None = None) -> Path:
    raw = lancedb_path or os.getenv("LANCEDB_PATH") or DEFAULT_LANCEDB_PATH
    return Path(raw)


def _escape_sql_literal(value: str) -> str:
    return value.replace("'", "''")


def _upsert_text_entries(
    entries: list[dict[str, str]],
    *,
    lancedb_path: str | Path | None = None,
    table_name: str = DEFAULT_TABLE_NAME,
    embedder: TextEmbedder | None = None,
    chunk_size: int = 800,
    overlap: int = 120,
    dry_run: bool = False,
) -> dict[str, int]:
    """Indexa entradas de texto en LanceDB de forma idempotente usando content_hash."""
    load_dotenv()
    import lancedb

    resolved_path = _resolve_lancedb_path(lancedb_path)
    resolved_path.mkdir(parents=True, exist_ok=True)
    db = lancedb.connect(str(resolved_path))
    table_exists = table_name in db.table_names()
    table = db.open_table(table_name) if table_exists else None

    existing_hashes: dict[str, set[str]] = {}
    if table is not None:
        arrow_tbl = table.to_arrow()
        if "source" in arrow_tbl.column_names and "content_hash" in arrow_tbl.column_names:
            sources = arrow_tbl["source"].to_pylist()
            hashes = arrow_tbl["content_hash"].to_pylist()
            for src, hsh in zip(sources, hashes):
                existing_hashes.setdefault(str(src), set()).add(str(hsh))

    active_embedder = embedder if embedder is not None else LocalEmbeddingModel()
    now_iso = datetime.now(timezone.utc).isoformat()

    stats = {"indexed": 0, "updated": 0, "skipped": 0, "chunks_added": 0}
    pending_records: list[dict[str, Any]] = []
    sources_to_replace: list[str] = []

    for entry in entries:
        text = entry["text"]
        if not text.strip():
            continue

        source = entry["source"]
        content_hash = compute_content_hash(text)
        prev_hashes = existing_hashes.get(source)

        if prev_hashes == {content_hash}:
            stats["skipped"] += 1
            continue

        chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        if not chunks:
            continue

        if prev_hashes is not None:
            stats["updated"] += 1
            sources_to_replace.append(source)
        else:
            stats["indexed"] += 1

        vectors = active_embedder.embed(chunks)
        for idx, (chunk, vector) in enumerate(zip(chunks, vectors)):
            doc_id = hashlib.sha256(
                f"{source}:{content_hash}:{idx}".encode("utf-8")
            ).hexdigest()
            pending_records.append(
                {
                    "doc_id": doc_id,
                    "source": source,
                    "filename": entry["filename"],
                    "category": entry["category"],
                    "sensitivity": entry.get("sensitivity", "public"),
                    "doc_date": entry["doc_date"],
                    "indexed_at": now_iso,
                    "content_hash": content_hash,
                    "chunk_index": idx,
                    "text": chunk,
                    "vector": [float(v) for v in vector],
                }
            )
            stats["chunks_added"] += 1

    if dry_run or not pending_records:
        return stats

    if table is None:
        db.create_table(table_name, data=pending_records)
    else:
        for src in sources_to_replace:
            table.delete(f"source = '{_escape_sql_literal(src)}'")
        table.add(pending_records)

    return stats


def index_documents(
    paths: list[Path],
    *,
    lancedb_path: str | Path | None = None,
    table_name: str = DEFAULT_TABLE_NAME,
    embedder: TextEmbedder | None = None,
    chunk_size: int = 800,
    overlap: int = 120,
    dry_run: bool = False,
    sensitivity: str | None = None,
) -> dict[str, int]:
    """Indexa archivos Markdown/PDF/TXT en LanceDB de forma idempotente."""
    entries: list[dict[str, str]] = []
    for raw_path in paths:
        path = Path(raw_path)
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        text = read_document_text(path)
        if not text.strip():
            continue
        doc_date = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).strftime(
            "%Y-%m-%d"
        )
        entries.append(
            {
                "source": str(path.resolve()),
                "filename": path.name,
                "category": _infer_category(path),
                "sensitivity": sensitivity or _infer_sensitivity(path),
                "doc_date": doc_date,
                "text": text,
            }
        )
    return _upsert_text_entries(
        entries,
        lancedb_path=lancedb_path,
        table_name=table_name,
        embedder=embedder,
        chunk_size=chunk_size,
        overlap=overlap,
        dry_run=dry_run,
    )


def index_text_document(
    text: str,
    *,
    source: str,
    filename: str,
    category: str,
    doc_date: str | None = None,
    lancedb_path: str | Path | None = None,
    table_name: str = DEFAULT_TABLE_NAME,
    embedder: TextEmbedder | None = None,
    chunk_size: int = 800,
    overlap: int = 120,
    dry_run: bool = False,
    sensitivity: str = "public",
) -> dict[str, int]:
    """Indexa un documento en memoria (ej. post-mortem) en LanceDB sin duplicar."""
    if not _SAFE_CATEGORY_RE.match(category):
        raise ValueError(f"Categoría inválida para indexación RAG: {category}")
    resolved_date = (doc_date or datetime.now(timezone.utc).strftime("%Y-%m-%d"))[:10]
    return _upsert_text_entries(
        [
            {
                "source": source,
                "filename": filename,
                "category": category,
                "sensitivity": sensitivity,
                "doc_date": resolved_date,
                "text": text,
            }
        ],
        lancedb_path=lancedb_path,
        table_name=table_name,
        embedder=embedder,
        chunk_size=chunk_size,
        overlap=overlap,
        dry_run=dry_run,
    )


def search_documents(
    query: str,
    *,
    lancedb_path: str | Path | None = None,
    top_k: int = 5,
    category: str | None = None,
    max_doc_date: str | None = None,
    table_name: str = DEFAULT_TABLE_NAME,
    embedder: TextEmbedder | None = None,
    exclude_private: bool = False,
) -> list[dict[str, Any]]:
    """Realiza una búsqueda semántica en LanceDB con filtro opcional point-in-time."""
    load_dotenv()
    if not query.strip() or top_k <= 0:
        return []

    cutoff_date: str | None = None
    if max_doc_date is not None and max_doc_date.strip():
        cutoff_date = max_doc_date.strip()[:10]
        if not _ISO_DATE_RE.match(cutoff_date):
            raise ValueError(f"max_doc_date inválida (se esperaba YYYY-MM-DD): {max_doc_date!r}")

    import lancedb

    resolved_path = _resolve_lancedb_path(lancedb_path)
    if not resolved_path.exists():
        return []

    db = lancedb.connect(str(resolved_path))
    if table_name not in db.table_names():
        return []

    table = db.open_table(table_name)
    active_embedder = embedder if embedder is not None else LocalEmbeddingModel()
    query_vec = active_embedder.embed([query])[0]

    search_req = table.search([float(v) for v in query_vec])
    where_clauses: list[str] = []
    if category:
        if not _SAFE_CATEGORY_RE.match(category):
            raise ValueError(f"Categoría inválida para filtro RAG: {category}")
        where_clauses.append(f"category = '{category}'")
    if cutoff_date is not None:
        where_clauses.append(f"doc_date <= '{cutoff_date}'")

    if where_clauses:
        expr = " AND ".join(where_clauses)
        try:
            search_req = search_req.where(expr, prefilter=True)
        except TypeError:
            search_req = search_req.where(expr)

    fetch_limit = int(top_k) * 3 if exclude_private else int(top_k)
    rows = search_req.limit(fetch_limit).to_list()
    results: list[dict[str, Any]] = []
    for row in rows:
        if exclude_private and _is_private_record(row):
            continue
        doc_date = str(row.get("doc_date", ""))[:10]
        if cutoff_date is not None and doc_date and doc_date > cutoff_date:
            continue
        results.append(
            {
                "source": row.get("source", ""),
                "filename": row.get("filename", ""),
                "category": row.get("category", ""),
                "sensitivity": row.get("sensitivity", "public"),
                "doc_date": row.get("doc_date", ""),
                "content_hash": row.get("content_hash", ""),
                "chunk_index": int(row.get("chunk_index", 0)),
                "text": row.get("text", ""),
                "distance": float(row.get("_distance", 0.0)),
            }
        )
        if len(results) >= int(top_k):
            break
    return results
