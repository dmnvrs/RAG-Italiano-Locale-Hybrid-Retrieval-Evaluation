"""Fase 3: esegue una ricerca esclusivamente vettoriale.

La domanda viene codificata con lo stesso modello E5 usato per i documenti.
Il vettore della query viene confrontato con l'indice HNSW di ChromaDB.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.embeddings import DEFAULT_MODEL, embed_query, load_sentence_transformer
from src.vector_store import (
    DEFAULT_COLLECTION,
    create_persistent_client,
    get_collection,
    search_collection,
)


def parse_args() -> argparse.Namespace:
    """Definisce domanda, database, modello e numero di risultati."""
    parser = argparse.ArgumentParser(
        description="Esegue una ricerca semantica nella collection Chroma."
    )
    parser.add_argument("question", help="Domanda in italiano racchiusa tra virgolette")
    parser.add_argument("--database", type=Path, default=Path("chroma_db"))
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--top-k", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    """Genera l'embedding della domanda e stampa i chunk più vicini."""
    # È fondamentale usare lo stesso modello e la stessa dimensione
    # dell'indice; altrimenti Chroma rifiuterebbe la query.
    args = parse_args()
    encoder = load_sentence_transformer(args.model)
    query_vector = embed_query(args.question, encoder)

    client = create_persistent_client(args.database)
    collection = get_collection(
        client,
        args.collection,
        expected_model=args.model,
    )
    results = search_collection(collection, query_vector, top_k=args.top_k)

    if not results:
        raise SystemExit("La collection è vuota. Eseguire prima index_chroma.py.")

    print(f"Domanda: {args.question}\n")
    for result in results:
        print(
            f"[{result['rank']}] {result['source']} | "
            f"{result['chunk_id']} | similarità={result['similarity']:.4f}"
        )
        print(f"{result['text']}\n")


if __name__ == "__main__":
    main()
