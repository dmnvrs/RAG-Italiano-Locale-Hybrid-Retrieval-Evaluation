"""RAG adattivo: retrieval instradato e generazione finale con Ollama."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.artifact_integrity import summarize_records
from src.adaptive_retriever import adaptive_search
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
from src.reranker import DEFAULT_RERANKER_MODEL, load_cross_encoder, rerank_results
from src.vector_store import (
    DEFAULT_COLLECTION,
    create_persistent_client,
    get_collection,
)


def parse_args() -> argparse.Namespace:
    """Configura retrieval adattivo, contesto e modello Ollama."""
    parser = argparse.ArgumentParser(description="RAG adattivo con Ollama.")
    parser.add_argument("question")
    parser.add_argument("--chunks", type=Path, default=Path("output/chunks.jsonl"))
    parser.add_argument("--database", type=Path, default=Path("chroma_db"))
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--embedding-model", default=DEFAULT_MODEL)
    parser.add_argument("--ollama-model", default=DEFAULT_OLLAMA_MODEL)
    parser.add_argument("--ollama-host", default=DEFAULT_OLLAMA_HOST)
    parser.add_argument("--candidate-k", type=int, default=30)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument(
        "--rerank",
        action="store_true",
        help="Applica il cross-encoder ai candidati prima di costruire il contesto.",
    )
    parser.add_argument("--reranker-model", default=DEFAULT_RERANKER_MODEL)
    parser.add_argument("--reranker-batch-size", type=int, default=16)
    parser.add_argument("--max-context-chars", type=int, default=8_000)
    parser.add_argument("--show-context", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Recupera con routing adattivo e genera una risposta citata."""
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
    # Se è richiesto il reranking, il retriever conserva l'intero insieme dei
    # candidati; sarà il cross-encoder a selezionare i top-k finali.
    retrieval_final_k = args.candidate_k if args.rerank else args.top_k
    results, diagnostics = adaptive_search(
        args.question,
        query_vector,
        collection,
        chunks,
        candidate_k=args.candidate_k,
        final_k=retrieval_final_k,
        rrf_k=args.rrf_k,
    )
    if not results:
        print("Non dispongo di informazioni sufficienti nei documenti forniti.")
        return
    if args.rerank:
        results = rerank_results(
            args.question,
            results,
            load_cross_encoder(args.reranker_model),
            top_k=args.top_k,
            batch_size=args.reranker_batch_size,
        )

    context = build_context(results, max_chars=args.max_context_chars)
    if args.show_context:
        print(f"--- CONTESTO ADATTIVO ---\n{context}\n")

    answer = generate_answer(
        create_ollama_client(args.ollama_host),
        build_messages(args.question, context),
        model=args.ollama_model,
    )
    print(f"Domanda: {args.question}")
    print(
        f"Routing: {diagnostics['query_type']} | "
        f"Reranking: {'attivo' if args.rerank else 'disattivo'}\n"
    )
    print(answer)
    print("\nFonti recuperate:")
    for result in results:
        rerank_info = (
            f"; rerank={float(result['rerank_score']):.6f}"
            if "rerank_score" in result
            else ""
        )
        print(
            f"- {result['source']}, {result['chunk_id']} "
            f"(exact={result['exact_match']}; RRF={result['rrf_score']:.6f}"
            f"{rerank_info})"
        )


if __name__ == "__main__":
    main()
