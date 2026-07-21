"""Fase 5: esegue la baseline lessicale BM25.

Questo comando non usa embedding, ChromaDB o Ollama. Serve a osservare in modo
isolato il comportamento della ricerca basata sulle parole.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.bm25_retriever import BM25Retriever, tokenize
from src.embeddings import load_chunks_jsonl


def parse_args() -> argparse.Namespace:
    """Definisce domanda, file dei chunk e numero massimo di risultati."""
    parser = argparse.ArgumentParser(
        description="Esegue una ricerca lessicale BM25 sui chunk della fase 1."
    )
    parser.add_argument("question", help="Domanda in italiano")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("output/chunks.jsonl"),
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--show-tokens",
        action="store_true",
        help="Mostra i token prodotti per la domanda.",
    )
    return parser.parse_args()


def main() -> None:
    """Costruisce BM25 in memoria e stampa la classifica lessicale."""
    args = parse_args()
    chunks = load_chunks_jsonl(args.input)
    retriever = BM25Retriever(chunks)
    results = retriever.search(args.question, top_k=args.top_k)

    print(f"Domanda: {args.question}")
    if args.show_tokens:
        print(f"Token: {tokenize(args.question)}")
    print()

    if not results:
        print("Nessun chunk contiene i termini della domanda.")
        return

    for result in results:
        print(
            f"[{result['rank']}] {result['source']} | "
            f"{result['chunk_id']} | BM25={result['bm25_score']:.4f}"
        )
        print(f"{result['text']}\n")


if __name__ == "__main__":
    main()
