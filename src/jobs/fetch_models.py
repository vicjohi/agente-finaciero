"""Descarga única del modelo de embeddings dentro de HF_HOME."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-m3"
DEFAULT_HF_HOME = "/hf"


def fetch_embedding_model(
    model_name: str | None = None,
    hf_home: str | Path | None = None,
) -> Path:
    """Descarga y almacena en caché local el modelo de embeddings configurado."""
    load_dotenv()

    if os.getenv("HF_HUB_OFFLINE", "0") == "1":
        raise RuntimeError(
            "HF_HUB_OFFLINE=1 está activo. Ejecuta este job con "
            "'docker compose run --rm fetch-models' (HF_HUB_OFFLINE=0)."
        )

    resolved_model = model_name or os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    resolved_home = Path(hf_home or os.getenv("HF_HOME", DEFAULT_HF_HOME))
    resolved_home.mkdir(parents=True, exist_ok=True)

    # Importación diferida para no cargar torch al importar el módulo.
    from sentence_transformers import SentenceTransformer

    print(f"[fetch-models] Descargando '{resolved_model}' en '{resolved_home}'...")
    SentenceTransformer(resolved_model, cache_folder=str(resolved_home))
    print(f"[fetch-models] Modelo '{resolved_model}' disponible en caché local.")
    return resolved_home


def main() -> int:
    fetch_embedding_model()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
