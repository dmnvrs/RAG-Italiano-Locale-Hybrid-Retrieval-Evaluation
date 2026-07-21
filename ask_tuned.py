"""RAG che usa automaticamente la configurazione prodotta dal tuner."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.context_builder import build_context, build_messages
from src.artifact_integrity import summarize_records
from src.embeddings import DEFAULT_MODEL, embed_query, load_chunks_jsonl, load_sentence_transformer
from src.generator import (
    DEFAULT_OLLAMA_HOST,
    DEFAULT_OLLAMA_MODEL,
    create_ollama_client,
    generate_answer,
)
from src.retrieval_config import RetrievalConfig
from src.tuned_retriever import tuned_search
from src.vector_store import create_persistent_client, get_collection


def main() -> None:
    """Recupera con parametri appresi e genera la risposta tramite Ollama."""
    parser = argparse.ArgumentParser(description="RAG con retrieval auto-tuned.")
    parser.add_argument("question")
    parser.add_argument("--chunks", type=Path, default=Path("output/chunks.jsonl"))
    parser.add_argument("--database", type=Path, default=Path("chroma_db"))
    parser.add_argument("--collection", default="rag_italiano")
    parser.add_argument("--embedding-model", default=DEFAULT_MODEL)
    parser.add_argument("--ollama-model", default=DEFAULT_OLLAMA_MODEL)
    parser.add_argument("--ollama-host", default=DEFAULT_OLLAMA_HOST)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("output/retrieval_config.json"),
    )
    parser.add_argument("--show-context", action="store_true")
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
    if not results:
        print("Non dispongo di informazioni sufficienti nei documenti forniti.")
        return
    context = build_context(results)
    if args.show_context:
        print(f"--- CONTESTO AUTO-TUNED ---\n{context}\n")
    answer = generate_answer(
        create_ollama_client(args.ollama_host),
        build_messages(args.question, context),
        model=args.ollama_model,
    )
    print(answer)
    print("\nFonti:")
    for result in results:
        print(f"- {result['source']}, {result['chunk_id']}")


if __name__ == "__main__":
    main()
