"""Fase 6: confronta vector search e BM25, poi applica RRF.

L'output espone i ranghi originali per rendere la fusione completamente
osservabile. Ollama non viene chiamato in questo comando.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.artifact_integrity import summarize_records
from src.embeddings import (
    DEFAULT_MODEL,
    embed_query,
    load_chunks_jsonl,
    load_sentence_transformer,
)
from src.hybrid_retriever import hybrid_search
from src.vector_store import (
    DEFAULT_COLLECTION,
    create_persistent_client,
    get_collection,
)


def parse_args() -> argparse.Namespace:
    """Configura i due retriever e i parametri della fusione."""
    parser = argparse.ArgumentParser(
        description="Ricerca ibrida: vector + BM25 + Reciprocal Rank Fusion."
    )
    parser.add_argument("question", help="Domanda in italiano")
    parser.add_argument(
        "--chunks",
        type=Path,
        default=Path("output/chunks.jsonl"),
    )
    parser.add_argument("--database", type=Path, default=Path("chroma_db"))
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--embedding-model", default=DEFAULT_MODEL)
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--rrf-k", type=int, default=60)
    return parser.parse_args()


def format_rank(value: object) -> str:
    """Rende leggibile un rango mancante usando un trattino."""
    return str(value) if value is not None else "-"


def main() -> None:
    """Esegue entrambi i retriever e stampa la classifica RRF."""
    args = parse_args()
    chunks = load_chunks_jsonl(args.chunks)
    summary = summarize_records(chunks, require_embeddings=False)
    encoder = load_sentence_transformer(args.embedding_model)
    query_vector = embed_query(args.question, encoder)
    client = create_persistent_client(args.database)
    collection = get_collection(
        client,
        args.collection,
        expected_count=summary.count,
        expected_model=args.embedding_model,
        expected_fingerprint=summary.corpus_fingerprint,
    )

    fused, _, _ = hybrid_search(
        args.question,
        query_vector,
        collection,
        chunks,
        candidate_k=args.candidate_k,
        final_k=args.top_k,
        rrf_k=args.rrf_k,
    )

    print(f"Domanda: {args.question}\n")
    if not fused:
        print("Nessun risultato.")
        return

    for result in fused:
        ranks = result["retriever_ranks"]
        print(
            f"[{result['rank']}] {result['source']} | {result['chunk_id']} | "
            f"RRF={result['rrf_score']:.6f} | "
            f"vector_rank={format_rank(ranks.get('vector'))} | "
            f"bm25_rank={format_rank(ranks.get('bm25'))}"
        )
        print(f"{result['text']}\n")


if __name__ == "__main__":
    main()
