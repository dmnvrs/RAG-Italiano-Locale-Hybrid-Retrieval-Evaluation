"""Fase 3: ricrea un indice ChromaDB dagli embedding già calcolati.

La collection viene ricostruita per impostazione predefinita: un indice più
vecchio non può così conservare record assenti nel corpus corrente.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from src.artifact_integrity import scan_jsonl
from src.embeddings import iter_chunks_jsonl
from src.vector_store import (
    DEFAULT_COLLECTION,
    create_collection,
    create_persistent_client,
    index_records,
)


def parse_args() -> argparse.Namespace:
    """Configura input JSONL, database, collection e batch di scrittura."""
    parser = argparse.ArgumentParser(
        description="Indicizza in Chroma gli embedding della fase 2."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("output/embeddings.jsonl"),
    )
    parser.add_argument("--database", type=Path, default=Path("chroma_db"))
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--batch-size", type=int, default=500)
    return parser.parse_args()


def main() -> None:
    """Apre ChromaDB e indicizza i record in batch."""
    args = parse_args()
    # La prima scansione valida provenienza e consistenza senza mantenere in
    # memoria i vettori. La seconda li invia a Chroma per batch.
    summary = scan_jsonl(args.input, require_embeddings=True)
    open_started = time.perf_counter()
    client = create_persistent_client(args.database)
    collection = create_collection(
        client,
        args.collection,
        recreate=True,
        metadata={
            "embedding_model": str(summary.embedding_model),
            "embedding_dimension": int(summary.embedding_dimension or 0),
            "record_count": summary.count,
            "corpus_fingerprint": summary.corpus_fingerprint,
        },
    )
    open_elapsed = time.perf_counter() - open_started
    index_started = time.perf_counter()
    indexed = index_records(
        collection,
        iter_chunks_jsonl(args.input),
        batch_size=args.batch_size,
    )
    index_elapsed = time.perf_counter() - index_started
    if indexed != summary.count or int(collection.count()) != summary.count:
        raise RuntimeError(
            "Indicizzazione incompleta: il conteggio Chroma non coincide con "
            "il file degli embedding"
        )
    database_bytes = sum(
        path.stat().st_size for path in args.database.rglob("*") if path.is_file()
    )

    print(f"Record indicizzati: {indexed}")
    print(f"Record presenti nella collection: {collection.count()}")
    print(f"Database: {args.database.resolve()}")
    print(f"Collection: {args.collection}")
    print(f"Apertura database: {open_elapsed:.3f} s")
    print(f"Indicizzazione: {index_elapsed:.3f} s")
    print(f"Throughput indicizzazione: {indexed / index_elapsed:.2f} record/s")
    print(f"Dimensione database: {database_bytes / 1_048_576:.2f} MiB")


if __name__ == "__main__":
    main()
