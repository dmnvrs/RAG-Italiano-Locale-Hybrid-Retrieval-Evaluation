"""Fase 2: trasforma i chunk in embedding E5 e li salva in JSONL.

Il modello viene caricato una sola volta. I chunk conservano testo e metadati;
il vettore viene aggiunto come nuovo campo, così il risultato è autosufficiente.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from src.embeddings import (
    DEFAULT_MODEL,
    embed_jsonl_file,
    load_sentence_transformer,
)


def parse_args() -> argparse.Namespace:
    """Raccoglie percorsi, modello e dimensione dei batch."""
    parser = argparse.ArgumentParser(
        description="Genera embedding E5 normalizzati per i chunk della fase 1."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("output/chunks.jsonl"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/embeddings.jsonl"),
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


def main() -> None:
    """Carica chunk, genera vettori normalizzati e scrive il risultato."""
    args = parse_args()
    # Il primo caricamento può scaricare il modello da Hugging Face; i
    # caricamenti successivi usano normalmente la cache locale.
    print(f"Caricamento modello: {args.model}")
    load_started = time.perf_counter()
    encoder = load_sentence_transformer(args.model)
    load_elapsed = time.perf_counter() - load_started
    encode_started = time.perf_counter()
    record_count, dimension = embed_jsonl_file(
        args.input,
        args.output,
        encoder,
        model_name=args.model,
        batch_size=args.batch_size,
    )
    encode_elapsed = time.perf_counter() - encode_started

    print(f"Chunk elaborati: {record_count}")
    print(f"Dimensione embedding: {dimension}")
    print(f"Output: {args.output.resolve()}")
    print(f"Caricamento modello: {load_elapsed:.3f} s")
    print(f"Generazione embedding: {encode_elapsed:.3f} s")
    print(f"Throughput embedding: {record_count / encode_elapsed:.2f} chunk/s")
    print(f"Dimensione JSONL: {args.output.stat().st_size / 1_048_576:.2f} MiB")


if __name__ == "__main__":
    main()
