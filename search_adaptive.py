"""Comando diagnostico per il retrieval adattivo della fase 8."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.artifact_integrity import summarize_records
from src.adaptive_retriever import adaptive_search
from src.embeddings import (
    DEFAULT_MODEL,
    embed_query,
    load_chunks_jsonl,
    load_sentence_transformer,
)
from src.vector_store import (
    DEFAULT_COLLECTION,
    create_persistent_client,
    get_collection,
)


def parse_args() -> argparse.Namespace:
    """Configura corpus, indice, modello e parametri della fusione."""
    parser = argparse.ArgumentParser(
        description=(
            "Retrieval adattivo: hybrid/RRF per codici, vector per query "
            "descrittive."
        )
    )
    parser.add_argument("question")
    parser.add_argument("--chunks", type=Path, default=Path("output/chunks.jsonl"))
    parser.add_argument("--database", type=Path, default=Path("chroma_db"))
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--embedding-model", default=DEFAULT_MODEL)
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--rrf-k", type=int, default=60)
    return parser.parse_args()


def main() -> None:
    """Classifica la query e stampa risultati e segnali diagnostici."""
    args = parse_args()
    chunks = load_chunks_jsonl(args.chunks)
    summary = summarize_records(chunks, require_embeddings=False)
    encoder = load_sentence_transformer(args.embedding_model)
    query_vector = embed_query(args.question, encoder)
    collection = get_collection(
        create_persistent_client(args.database),
        args.collection,
        expected_count=summary.count,
        expected_model=args.embedding_model,
        expected_fingerprint=summary.corpus_fingerprint,
    )
    results, diagnostics = adaptive_search(
        args.question,
        query_vector,
        collection,
        chunks,
        candidate_k=args.candidate_k,
        final_k=args.top_k,
        rrf_k=args.rrf_k,
    )

    print(f"Domanda: {args.question}")
    print(f"Tipo: {diagnostics['query_type']}")
    print(f"Identificativi: {diagnostics['identifiers']}")
    print(f"Pesi: {diagnostics['weights']}\n")

    for result in results:
        ranks = result["retriever_ranks"]
        print(
            f"[{result['rank']}] {result['source']} | {result['chunk_id']} | "
            f"exact={result['exact_match']} | RRF={result['rrf_score']:.6f} | "
            f"vector={ranks.get('vector', '-')} | BM25={ranks.get('bm25', '-')}"
        )
        print(f"{result['text']}\n")


if __name__ == "__main__":
    main()
