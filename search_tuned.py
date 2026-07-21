"""Ricerca che carica automaticamente i parametri selezionati dal tuner."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.artifact_integrity import summarize_records
from src.embeddings import DEFAULT_MODEL, embed_query, load_chunks_jsonl, load_sentence_transformer
from src.retrieval_config import RetrievalConfig
from src.tuned_retriever import tuned_search
from src.vector_store import create_persistent_client, get_collection


def main() -> None:
    """Carica configurazione, esegue retrieval e mostra i pesi utilizzati."""
    parser = argparse.ArgumentParser(description="Ricerca con parametri auto-tuned.")
    parser.add_argument("question")
    parser.add_argument("--chunks", type=Path, default=Path("output/chunks.jsonl"))
    parser.add_argument("--database", type=Path, default=Path("chroma_db"))
    parser.add_argument("--collection", default="rag_italiano")
    parser.add_argument("--embedding-model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("output/retrieval_config.json"),
    )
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
    results = tuned_search(
        args.question,
        query_vector,
        collection,
        chunks,
        config,
    )

    print(f"Config: vector={config.vector_weight}, BM25={config.bm25_weight}, "
          f"rrf_k={config.rrf_k}, candidate_k={config.candidate_k}\n")
    for result in results:
        print(
            f"[{result['rank']}] {result['source']} | {result['chunk_id']} | "
            f"RRF={result['rrf_score']:.6f}"
        )
        print(f"{result['text']}\n")


if __name__ == "__main__":
    main()
