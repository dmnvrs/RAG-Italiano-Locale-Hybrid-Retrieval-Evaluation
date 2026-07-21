"""Ricerca auto-tuned seguita dal cross-encoder reranker."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from src.artifact_integrity import summarize_records
from src.embeddings import DEFAULT_MODEL, embed_query, load_chunks_jsonl, load_sentence_transformer
from src.reranker import DEFAULT_RERANKER_MODEL, load_cross_encoder, rerank_results
from src.retrieval_config import RetrievalConfig
from src.tuned_retriever import tuned_search
from src.vector_store import create_persistent_client, get_collection


def main() -> None:
    """Recupera molti candidati, li riordina e stampa entrambi i ranghi."""
    parser = argparse.ArgumentParser(description="Retrieval auto-tuned + reranker.")
    parser.add_argument("question")
    parser.add_argument("--chunks", type=Path, default=Path("output/chunks.jsonl"))
    parser.add_argument("--database", type=Path, default=Path("chroma_db"))
    parser.add_argument("--collection", default="rag_italiano")
    parser.add_argument("--embedding-model", default=DEFAULT_MODEL)
    parser.add_argument("--reranker-model", default=DEFAULT_RERANKER_MODEL)
    parser.add_argument("--config", type=Path, default=Path("output/retrieval_config.json"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    config = RetrievalConfig.load(args.config)
    chunks = load_chunks_jsonl(args.chunks)
    summary = summarize_records(chunks, require_embeddings=False)
    config.validate_provenance(
        embedding_model=args.embedding_model,
        corpus_fingerprint=summary.corpus_fingerprint,
        chunk_count=summary.count,
    )
    query_vector = (
        embed_query(args.question, load_sentence_transformer(args.embedding_model))
        if config.vector_weight > 0
        else None
    )
    collection = get_collection(
        create_persistent_client(args.database),
        args.collection,
        expected_count=summary.count,
        expected_model=args.embedding_model,
        expected_fingerprint=summary.corpus_fingerprint,
    )

    # Per il reranking servono tutti i candidati, non soltanto il final_k della
    # configurazione. ``replace`` crea una copia immutabile con final_k esteso.
    candidate_config = replace(config, final_k=config.candidate_k)
    candidates = tuned_search(
        args.question,
        query_vector,
        collection,
        chunks,
        candidate_config,
    )
    results = rerank_results(
        args.question,
        candidates,
        load_cross_encoder(args.reranker_model),
        top_k=args.top_k,
        batch_size=args.batch_size,
    )

    for result in results:
        print(
            f"[{result['rank']}] {result['source']} | {result['chunk_id']} | "
            f"rerank={result['rerank_score']:.6f} | "
            f"retrieval_rank={result['retrieval_rank']}"
        )
        print(f"{result['text']}\n")


if __name__ == "__main__":
    main()
