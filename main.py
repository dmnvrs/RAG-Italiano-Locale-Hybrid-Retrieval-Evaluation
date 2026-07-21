"""Fase 1: crea i chunk a partire dai documenti TXT.

Questo è il punto di ingresso della pipeline documentale. Legge i parametri
della riga di comando, delega il lavoro a ``src.pipeline`` e stampa un riepilogo.
Non contiene logica di embedding, retrieval o generazione.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from src.pipeline import run_pipeline


def parse_args() -> argparse.Namespace:
    """Definisce i parametri configurabili della fase di ingestione."""
    parser = argparse.ArgumentParser(
        description="Carica file TXT UTF-8, li normalizza e crea chunk JSONL."
    )
    parser.add_argument("--input-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("output/chunks.jsonl"))
    parser.add_argument("--chunk-size", type=int, default=700)
    parser.add_argument("--chunk-overlap", type=int, default=100)
    parser.add_argument(
        "--document-context-chars",
        type=int,
        default=1_200,
        help=(
            "Caratteri iniziali del documento aggiunti soltanto all'embedding "
            "di ogni chunk; 0 disabilita il contextual retrieval."
        ),
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Stampa anche il testo dei chunk.",
    )
    parser.add_argument(
        "--list-chunks",
        action="store_true",
        help=(
            "Elenca tutti i chunk. Per impostazione predefinita viene stampato "
            "soltanto il riepilogo, così i corpus grandi non saturano il terminale."
        ),
    )
    return parser.parse_args()


def main() -> None:
    """Esegue caricamento, normalizzazione, chunking e salvataggio JSONL."""
    args = parse_args()
    # La funzione di pipeline restituisce anche gli oggetti in memoria, utili
    # per stampare statistiche senza rileggere il file appena creato.
    started = time.perf_counter()
    documents, chunks = run_pipeline(
        input_dir=args.input_dir,
        output_path=args.output,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        document_context_chars=args.document_context_chars,
    )
    elapsed = time.perf_counter() - started

    print(f"Documenti caricati: {len(documents)}")
    print(f"Chunk creati: {len(chunks)}")
    print(f"Output: {args.output.resolve()}")
    print(f"Tempo ingestione/chunking: {elapsed:.3f} s")
    print(f"Throughput documenti: {len(documents) / elapsed:.2f} documenti/s")
    print(f"Throughput chunk: {len(chunks) / elapsed:.2f} chunk/s")
    print(f"Dimensione JSONL: {args.output.stat().st_size / 1_048_576:.2f} MiB")

    # Un benchmark brutale può produrre oltre centomila chunk. L'elenco viene
    # quindi mostrato soltanto su richiesta esplicita; ``--preview`` implica
    # naturalmente anche la visualizzazione degli identificativi.
    if args.list_chunks or args.preview:
        for chunk in chunks:
            print(
                f"- {chunk.chunk_id} | {chunk.source} | "
                f"caratteri {chunk.start_char}:{chunk.end_char}"
            )
            if args.preview:
                print(f"  {chunk.text}\n")


if __name__ == "__main__":
    main()
