"""Fase 4: RAG vettoriale end-to-end con Ollama.

Sequenza: domanda -> embedding E5 -> ChromaDB -> contesto -> prompt -> Ollama.
È mantenuto come baseline per confrontarlo con il successivo RAG ibrido.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.context_builder import build_context, build_messages
from src.embeddings import DEFAULT_MODEL, embed_query, load_sentence_transformer
from src.generator import (
    DEFAULT_OLLAMA_HOST,
    DEFAULT_OLLAMA_MODEL,
    create_ollama_client,
    generate_answer,
)
from src.vector_store import (
    DEFAULT_COLLECTION,
    create_persistent_client,
    get_collection,
    search_collection,
)


def parse_args() -> argparse.Namespace:
    """Espone i principali parametri del retrieval e della generazione."""
    parser = argparse.ArgumentParser(
        description="RAG vettoriale: recupera i chunk e risponde con Ollama."
    )
    parser.add_argument("question", help="Domanda in italiano")
    parser.add_argument("--database", type=Path, default=Path("chroma_db"))
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--embedding-model", default=DEFAULT_MODEL)
    parser.add_argument("--ollama-model", default=DEFAULT_OLLAMA_MODEL)
    parser.add_argument("--ollama-host", default=DEFAULT_OLLAMA_HOST)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--max-context-chars", type=int, default=8_000)
    parser.add_argument(
        "--min-similarity",
        type=float,
        default=0.0,
        help="Soglia sperimentale; 0 disabilita il filtro.",
    )
    parser.add_argument(
        "--show-context",
        action="store_true",
        help="Mostra i chunk passati al modello.",
    )
    return parser.parse_args()


def main() -> None:
    """Recupera il contesto vettoriale e genera una risposta citata."""
    args = parse_args()

    # Retrieval: la domanda viene trasformata in un vettore normalizzato.
    encoder = load_sentence_transformer(args.embedding_model)
    query_vector = embed_query(args.question, encoder)
    chroma_client = create_persistent_client(args.database)
    collection = get_collection(
        chroma_client,
        args.collection,
        expected_model=args.embedding_model,
    )
    results = search_collection(collection, query_vector, top_k=args.top_k)

    if not results:
        raise SystemExit("La collection è vuota. Eseguire prima index_chroma.py.")
    if float(results[0]["similarity"]) < args.min_similarity:
        print("Non dispongo di informazioni sufficienti nei documenti forniti.")
        return

    # Il context builder inserisce fonte e chunk_id prima di ogni testo.
    context = build_context(results, max_chars=args.max_context_chars)
    if args.show_context:
        print(f"--- CONTESTO RECUPERATO ---\n{context}\n")

    # Generazione: Ollama vede soltanto domanda, istruzioni e chunk recuperati.
    messages = build_messages(args.question, context)
    ollama_client = create_ollama_client(args.ollama_host)
    answer = generate_answer(
        ollama_client,
        messages,
        model=args.ollama_model,
    )

    print(f"Domanda: {args.question}\n")
    print(answer)
    print("\nFonti recuperate:")
    for result in results:
        print(
            f"- {result['source']}, {result['chunk_id']} "
            f"(similarità {result['similarity']:.4f})"
        )


if __name__ == "__main__":
    main()
