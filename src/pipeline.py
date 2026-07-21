"""Orchestrazione minimale della fase 1: load -> chunk -> JSONL."""

from __future__ import annotations

import json
import os
from pathlib import Path

from .chunk_documents import chunk_documents
from .load_documents import load_txt_documents
from .models import Chunk, Document


def save_chunks_jsonl(chunks: list[Chunk], output_path: Path) -> None:
    """Salva JSONL atomicamente, senza convertire gli accenti in escape."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".partial")
    try:
        with temporary_path.open("w", encoding="utf-8") as file:
            for chunk in chunks:
                line = json.dumps(chunk.to_dict(), ensure_ascii=False)
                file.write(line + "\n")
        os.replace(temporary_path, output_path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def run_pipeline(
    input_dir: Path,
    output_path: Path,
    chunk_size: int = 700,
    chunk_overlap: int = 100,
    document_context_chars: int = 1_200,
) -> tuple[list[Document], list[Chunk]]:
    """Esegue la fase documentale completa e restituisce gli oggetti creati."""
    documents = load_txt_documents(input_dir)
    if not documents:
        raise ValueError(f"Nessun documento TXT UTF-8 non vuoto in: {input_dir}")
    chunks = chunk_documents(
        documents,
        chunk_size,
        chunk_overlap,
        document_context_chars,
    )
    if not chunks:
        raise ValueError("Il chunking non ha prodotto alcun risultato")
    save_chunks_jsonl(chunks, output_path)
    return documents, chunks
