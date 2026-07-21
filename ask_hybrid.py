"""Fase 6: RAG ibrido end-to-end con BM25, vector search, RRF e Ollama.

La fusione decide quali chunk costruiranno il contesto; Ollama interviene solo
dopo il retrieval e non modifica la classifica.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.artifact_integrity import summarize_records
from src.context_builder import build_context, build_messages
from src.embeddings import (
    DEFAULT_MODEL,
    embed_query,
    load_chunks_jsonl,
    load_sentence_transformer,
)
from src.generator import (
    DEFAULT_OLLAMA_HOST,
    DEFAULT_OLLAMA_MODEL,
    create_ollama_client,
    generate_answer,
)
from src.hybrid_retriever import hybrid_search
from src.vector_store import (
    DEFAULT_COLLECTION,
    create_persistent_client,
    get_collection,
)


def parse_args() -> argparse.Namespace:
    """Configura corpus, retriever, RRF, contesto e modello generativo."""
    parser = argparse.ArgumentParser(
        description="RAG ibrido con BM25, vector search, RRF e Ollama."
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
    parser.add_argument("--ollama-model", default=DEFAULT_OLLAMA_MODEL)
    parser.add_argument("--ollama-host", default=DEFAULT_OLLAMA_HOST)
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--max-context-chars", type=int, default=8_000)
    parser.add_argument("--show-context", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Esegue retrieval ibrido, costruisce il prompt e interroga Ollama."""
    args = parse_args()
    chunks = load_chunks_jsonl(args.chunks)
    summary = summarize_records(chunks, require_embeddings=False)
    encoder = load_sentence_transformer(args.embedding_model)
    query_vector = embed_query(args.question, encoder)
    chroma_client = create_persistent_client(args.database)
    collection = get_collection(
        chroma_client,
        args.collection,
        expected_count=summary.count,
        expected_model=args.embedding_model,
        expected_fingerprint=summary.corpus_fingerprint,
    )

    # Le due liste originali non servono alla generazione, ma i loro ranghi
    # sono conservati dentro ciascun elemento della lista fusa.
    fused, _, _ = hybrid_search(
        args.question,
        query_vector,
        collection,
        chunks,
        candidate_k=args.candidate_k,
        final_k=args.top_k,
        rrf_k=args.rrf_k,
    )
    if not fused:
        print("Non dispongo di informazioni sufficienti nei documenti forniti.")
        return

    context = build_context(fused, max_chars=args.max_context_chars)
    if args.show_context:
        print(f"--- CONTESTO IBRIDO ---\n{context}\n")

    client = create_ollama_client(args.ollama_host)
    answer = generate_answer(
        client,
        build_messages(args.question, context),
        model=args.ollama_model,
    )

    print(f"Domanda: {args.question}\n")
    print(answer)
    print("\nFonti recuperate con RRF:")
    for result in fused:
        ranks = result["retriever_ranks"]
        print(
            f"- {result['source']}, {result['chunk_id']} "
            f"(RRF {result['rrf_score']:.6f}; "
            f"vector {ranks.get('vector', '-')}; "
            f"BM25 {ranks.get('bm25', '-')})"
        )


if __name__ == "__main__":
    main()
