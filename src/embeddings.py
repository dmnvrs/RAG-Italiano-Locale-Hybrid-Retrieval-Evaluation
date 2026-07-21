"""Caricamento, generazione e validazione degli embedding multilingual-E5.

E5 richiede prefissi diversi per documenti (``passage:``) e domande
(``query:``). Questo modulo centralizza tale regola per evitare inconsistenze.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Iterator, Protocol, Sequence


DEFAULT_MODEL = "intfloat/multilingual-e5-base"
# Snapshot Hugging Face realmente verificato. Il pin impedisce che una futura
# modifica pubblicata sotto lo stesso nome cambi silenziosamente i vettori.
DEFAULT_MODEL_REVISION = "d128750597153bb5987e10b1c3493a34e5a4502a"


class TextEncoder(Protocol):
    """Interfaccia minima richiesta a SentenceTransformer, utile nei test."""
    def encode(
        self,
        sentences: Sequence[str],
        *,
        batch_size: int,
        normalize_embeddings: bool,
        show_progress_bar: bool,
    ) -> object: ...


def iter_chunks_jsonl(path: Path) -> Iterator[dict[str, object]]:
    """Legge un JSONL progressivamente, validando ogni record.

    La lettura streaming è importante nei profili di carico: un file con oltre
    centomila embedding non deve essere materializzato interamente in RAM.
    """
    if not path.exists():
        raise FileNotFoundError(f"File dei chunk non trovato: {path}")

    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                chunk = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"JSON non valido alla riga {line_number} di {path}"
                ) from exc
            if not chunk.get("chunk_id") or not isinstance(chunk.get("text"), str):
                raise ValueError(
                    f"Chunk incompleto alla riga {line_number}: "
                    "servono chunk_id e text"
                )
            yield chunk


def load_chunks_jsonl(path: Path) -> list[dict[str, object]]:
    """Carica tutti i record; utile per corpus piccoli e indici BM25."""
    return list(iter_chunks_jsonl(path))


def load_sentence_transformer(model_name: str = DEFAULT_MODEL) -> TextEncoder:
    """Carica il modello e produce errori comprensibili sulle dipendenze."""
    try:
        from sentence_transformers import SentenceTransformer
    except ModuleNotFoundError as exc:
        if exc.name != "sentence_transformers":
            raise RuntimeError(
                "sentence-transformers è installato, ma una sua dipendenza "
                f"non è disponibile ({exc.name}). Creare un ambiente virtuale "
                "pulito e reinstallare requirements.txt con constraints-tested.txt."
            ) from exc
        raise RuntimeError(
            "La fase 2 richiede sentence-transformers. "
            "Installare le dipendenze con: "
            "python -m pip install -r requirements.txt -c constraints-tested.txt"
        ) from exc
    except ImportError as exc:
        raise RuntimeError(
            "sentence-transformers è presente, ma l'ambiente Python contiene "
            "dipendenze incompatibili. Non usare l'ambiente globale Anaconda: "
            "creare e selezionare .venv, quindi reinstallare "
            "requirements.txt con constraints-tested.txt."
        ) from exc
    try:
        revision = DEFAULT_MODEL_REVISION if model_name == DEFAULT_MODEL else None
        return SentenceTransformer(model_name, revision=revision)
    except OSError as exc:
        raise RuntimeError(
            f"Impossibile caricare il modello di embedding {model_name!r}. "
            "Alla prima esecuzione serve la rete; con --offline il modello "
            "deve essere già presente nella cache locale."
        ) from exc


def _as_list(vector: object) -> list[float]:
    """Uniforma array NumPy, tensori o liste in una lista Python di float."""
    if hasattr(vector, "tolist"):
        vector = vector.tolist()
    return [float(value) for value in vector]  # type: ignore[arg-type]


def validate_embedding(vector: list[float]) -> None:
    """Controlla che il vettore sia finito, non vuoto e normalizzato."""
    if not vector:
        raise ValueError("Il modello ha prodotto un embedding vuoto")
    if not all(math.isfinite(value) for value in vector):
        raise ValueError("L'embedding contiene valori non finiti")

    norm = math.sqrt(sum(value * value for value in vector))
    if not math.isclose(norm, 1.0, rel_tol=1e-3, abs_tol=1e-3):
        raise ValueError(f"L'embedding non è normalizzato (norma={norm:.6f})")


def embed_chunks(
    chunks: list[dict[str, object]],
    encoder: TextEncoder,
    *,
    model_name: str = DEFAULT_MODEL,
    batch_size: int = 32,
    show_progress_bar: bool = True,
) -> list[dict[str, object]]:
    """Genera un embedding E5 per ciascun chunk conservando i metadati."""
    if batch_size <= 0:
        raise ValueError("batch_size deve essere maggiore di zero")

    # E5 richiede il prefisso passage: per i documenti da indicizzare.
    passages: list[str] = []
    for chunk in chunks:
        text = str(chunk["text"])
        context = str(chunk.get("document_context", "")).strip()
        if context:
            passages.append(
                "passage: PASSAGGIO:\n"
                f"{text}\n\nCONTESTO DEL DOCUMENTO:\n{context}"
            )
        else:
            passages.append(f"passage: {text}")
    # SentenceTransformer gestisce internamente i mini-batch; normalize=True
    # permette di usare direttamente distanza coseno o prodotto scalare.
    encoded = encoder.encode(
        passages,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=show_progress_bar,
    )

    vectors = [_as_list(vector) for vector in encoded]  # type: ignore[union-attr]
    if len(vectors) != len(chunks):
        raise ValueError("Il numero di embedding non coincide con i chunk")

    records: list[dict[str, object]] = []
    for chunk, vector in zip(chunks, vectors):
        validate_embedding(vector)
        records.append(
            {
                **chunk,
                "embedding_model": model_name,
                "embedding_dimension": len(vector),
                "embedding": vector,
            }
        )
    return records


def save_embeddings_jsonl(
    records: list[dict[str, object]],
    output_path: Path,
) -> None:
    """Scrive record con testo, metadati e vettore in formato JSONL."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def embed_jsonl_file(
    input_path: Path,
    output_path: Path,
    encoder: TextEncoder,
    *,
    model_name: str = DEFAULT_MODEL,
    batch_size: int = 32,
) -> tuple[int, int]:
    """Genera e salva gli embedding per batch senza accumularli in memoria.

    Il file temporaneo viene rinominato soltanto al termine. Se il processo si
    interrompe, un JSONL parziale non può quindi essere scambiato per un
    artefatto completo in una fase successiva.
    """
    if batch_size <= 0:
        raise ValueError("batch_size deve essere maggiore di zero")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".partial")
    total = 0
    dimension = 0
    batch: list[dict[str, object]] = []

    try:
        with temporary_path.open("w", encoding="utf-8") as output_file:
            for chunk in iter_chunks_jsonl(input_path):
                batch.append(chunk)
                if len(batch) < batch_size:
                    continue
                records = embed_chunks(
                    batch,
                    encoder,
                    model_name=model_name,
                    batch_size=batch_size,
                    show_progress_bar=False,
                )
                for record in records:
                    output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                total += len(records)
                dimension = int(records[0]["embedding_dimension"])
                batch.clear()

            if batch:
                records = embed_chunks(
                    batch,
                    encoder,
                    model_name=model_name,
                    batch_size=batch_size,
                    show_progress_bar=False,
                )
                for record in records:
                    output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                total += len(records)
                dimension = int(records[0]["embedding_dimension"])

        if total == 0:
            raise ValueError("Nessun chunk da elaborare")
        os.replace(temporary_path, output_path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

    return total, dimension


def embed_query(
    query: str,
    encoder: TextEncoder,
    *,
    batch_size: int = 1,
) -> list[float]:
    """Prepara una domanda per E5; servirà nella fase di retrieval."""
    if not query.strip():
        raise ValueError("La domanda non può essere vuota")
    encoded = encoder.encode(
        [f"query: {query}"],
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    vector = _as_list(encoded[0])  # type: ignore[index]
    validate_embedding(vector)
    return vector
