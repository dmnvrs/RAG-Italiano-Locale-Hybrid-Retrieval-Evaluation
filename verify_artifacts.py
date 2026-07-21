"""Rifiuta artefatti mescolati prima di retrieval, tuning o benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from src.artifact_integrity import scan_jsonl, validate_questions
from src.embeddings import DEFAULT_MODEL
from src.vector_store import create_persistent_client, get_collection


def file_sha256(path: Path) -> str:
    """Calcola l'impronta del file senza caricarlo interamente in memoria."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    """Confronta corpus, embedding, domande e metadata della collection."""
    parser = argparse.ArgumentParser(description="Verifica integrità artefatti RAG.")
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--chunks", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--collection", required=True)
    parser.add_argument("--embedding-model", default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    chunks = scan_jsonl(args.chunks, require_embeddings=False)
    embeddings = scan_jsonl(args.embeddings, require_embeddings=True)
    if chunks.count != embeddings.count:
        raise SystemExit(
            f"ERRORE: chunk={chunks.count}, embedding={embeddings.count}"
        )
    if chunks.chunk_ids != embeddings.chunk_ids:
        raise SystemExit("ERRORE: gli ID di chunk ed embedding non coincidono")
    if chunks.sources != embeddings.sources:
        raise SystemExit("ERRORE: le fonti di chunk ed embedding non coincidono")
    if chunks.corpus_fingerprint != embeddings.corpus_fingerprint:
        raise SystemExit("ERRORE: embedding generati da un corpus differente")
    if embeddings.embedding_model != args.embedding_model:
        raise SystemExit(
            "ERRORE: modello embedding non coerente: "
            f"atteso {args.embedding_model}, trovato {embeddings.embedding_model}"
        )

    question_count = validate_questions(args.questions, chunks)
    collection = get_collection(
        create_persistent_client(args.database),
        args.collection,
        expected_count=chunks.count,
        expected_model=args.embedding_model,
        expected_dimension=embeddings.embedding_dimension,
        expected_fingerprint=chunks.corpus_fingerprint,
    )
    stored_record_count = int((collection.metadata or {}).get("record_count", -1))
    if stored_record_count != chunks.count:
        raise SystemExit(
            "ERRORE: record_count nei metadata Chroma non coincide con i chunk"
        )

    result = {
        "status": "ok",
        "question_count": question_count,
        "chunk_count": chunks.count,
        "embedding_count": embeddings.count,
        "collection_count": int(collection.count()),
        "source_count": len(chunks.sources),
        "embedding_model": embeddings.embedding_model,
        "embedding_dimension": embeddings.embedding_dimension,
        "corpus_fingerprint": chunks.corpus_fingerprint,
        "questions_sha256": file_sha256(args.questions),
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
