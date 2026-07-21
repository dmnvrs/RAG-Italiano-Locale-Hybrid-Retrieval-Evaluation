"""Adattatore sicuro tra i record del progetto e ChromaDB persistente."""

from __future__ import annotations

import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any


DEFAULT_COLLECTION = "rag_italiano"


def _is_collection_not_found(error: Exception) -> bool:
    """Riconosce il not-found di Chroma senza importarlo nei test leggeri."""
    return isinstance(error, KeyError) or error.__class__.__name__ in {
        "NotFoundError",
        "InvalidCollectionException",
    }


def create_persistent_client(path: Path) -> Any:
    """Crea un client locale che conserva l'indice tra le esecuzioni."""
    try:
        import chromadb
    except ImportError as exc:
        raise RuntimeError(
            "La fase 3 richiede chromadb. Installare le dipendenze con: "
            "python -m pip install -r requirements.txt -c constraints-tested.txt"
        ) from exc
    return chromadb.PersistentClient(path=str(path))


def create_collection(
    client: Any,
    name: str = DEFAULT_COLLECTION,
    *,
    recreate: bool = False,
    metadata: dict[str, object] | None = None,
) -> Any:
    """Crea una collection esplicitamente, opzionalmente eliminando la vecchia."""
    if recreate:
        try:
            client.get_collection(name=name, embedding_function=None)
        except Exception:  # la collection non esiste ancora
            pass
        else:
            client.delete_collection(name=name)

    collection_metadata: dict[str, object] = {"hnsw:space": "cosine"}
    if metadata:
        collection_metadata.update(metadata)
    return client.get_or_create_collection(
        name=name,
        embedding_function=None,
        metadata=collection_metadata,
    )


def get_collection(
    client: Any,
    name: str = DEFAULT_COLLECTION,
    *,
    expected_count: int | None = None,
    expected_model: str | None = None,
    expected_dimension: int | None = None,
    expected_fingerprint: str | None = None,
    require_non_empty: bool = True,
) -> Any:
    """Apre una collection esistente e ne verifica provenienza e dimensione.

    Questa funzione non crea mai un indice. Un refuso nel nome deve fallire
    immediatamente, altrimenti il sistema potrebbe sembrare una ricerca BM25
    valida mentre il ramo HNSW sta in realtà interrogando una collection vuota.
    """
    try:
        collection = client.get_collection(name=name, embedding_function=None)
    except Exception as exc:
        if _is_collection_not_found(exc):
            raise RuntimeError(
                f"Collection Chroma {name!r} non trovata. Eseguire "
                "index_chroma.py con gli stessi --database e --collection."
            ) from exc
        raise RuntimeError(
            f"Impossibile aprire la collection Chroma {name!r}: "
            f"{exc.__class__.__name__}: {exc}"
        ) from exc

    count = int(collection.count())
    if require_non_empty and count == 0:
        raise RuntimeError(f"La collection Chroma {name!r} è vuota")
    if expected_count is not None and count != expected_count:
        raise RuntimeError(
            f"Conteggio Chroma non coerente: attesi {expected_count}, trovati {count}"
        )

    stored = dict(collection.metadata or {})
    expectations = {
        "embedding_model": expected_model,
        "embedding_dimension": expected_dimension,
        "corpus_fingerprint": expected_fingerprint,
    }
    for key, expected in expectations.items():
        if expected is None:
            continue
        actual = stored.get(key)
        if str(actual) != str(expected):
            raise RuntimeError(
                f"Metadata Chroma non coerente per {key}: "
                f"atteso {expected!r}, trovato {actual!r}"
            )
    return collection


def _prepare_record(record: dict[str, object]) -> tuple[str, list[float], str, dict[str, object]]:
    """Valida un record e lo converte nel formato richiesto da Chroma."""
    chunk_id = record.get("chunk_id")
    text = record.get("text")
    vector = record.get("embedding")
    if not isinstance(chunk_id, str) or not chunk_id:
        raise ValueError("Record privo di chunk_id")
    if not isinstance(text, str) or not text:
        raise ValueError(f"Testo mancante per {chunk_id}")
    if not isinstance(vector, list) or not vector:
        raise ValueError(f"Embedding mancante per {chunk_id}")

    embedding = [float(value) for value in vector]
    if not all(math.isfinite(value) for value in embedding):
        raise ValueError(f"Embedding non finito per {chunk_id}")
    declared_dimension = int(record.get("embedding_dimension", 0))
    if declared_dimension != len(embedding):
        raise ValueError(
            f"Dimensione embedding errata per {chunk_id}: "
            f"dichiarata {declared_dimension}, reale {len(embedding)}"
        )

    metadata = {
        "document_id": str(record["document_id"]),
        "source": str(record["source"]),
        "chunk_index": int(record["chunk_index"]),
        "start_char": int(record["start_char"]),
        "end_char": int(record["end_char"]),
        "embedding_model": str(record["embedding_model"]),
    }
    return chunk_id, embedding, text, metadata


def index_records(
    collection: Any,
    records: Iterable[dict[str, object]],
    *,
    batch_size: int = 500,
) -> int:
    """Valida e indicizza un iterable di record senza caricarlo tutto in RAM."""
    if batch_size <= 0:
        raise ValueError("batch_size deve essere maggiore di zero")

    ids: list[str] = []
    embeddings: list[list[float]] = []
    documents: list[str] = []
    metadatas: list[dict[str, object]] = []
    seen_ids: set[str] = set()
    expected_model: str | None = None
    expected_dimension: int | None = None
    indexed = 0

    def flush() -> None:
        nonlocal indexed
        if not ids:
            return
        collection.upsert(
            # Copie indipendenti: dopo la chiamata i buffer vengono riutilizzati
            # e nessun client deve osservare liste successivamente svuotate.
            ids=list(ids),
            embeddings=list(embeddings),
            documents=list(documents),
            metadatas=list(metadatas),
        )
        indexed += len(ids)
        ids.clear()
        embeddings.clear()
        documents.clear()
        metadatas.clear()

    for record in records:
        model = str(record.get("embedding_model", ""))
        dimension = int(record.get("embedding_dimension", 0))
        if not model or dimension <= 0:
            raise ValueError("Ogni record deve dichiarare modello e dimensione")
        if expected_model is None:
            expected_model, expected_dimension = model, dimension
        elif model != expected_model or dimension != expected_dimension:
            raise ValueError("Tutti i record devono usare lo stesso modello e dimensione")

        chunk_id, vector, text, metadata = _prepare_record(record)
        if chunk_id in seen_ids:
            raise ValueError(f"chunk_id duplicato: {chunk_id}")
        seen_ids.add(chunk_id)
        ids.append(chunk_id)
        embeddings.append(vector)
        documents.append(text)
        metadatas.append(metadata)
        if len(ids) >= batch_size:
            flush()
    flush()
    return indexed


def search_collection(
    collection: Any,
    query_embedding: list[float],
    *,
    top_k: int = 5,
    max_per_source: int | None = None,
    oversample_factor: int = 5,
) -> list[dict[str, object]]:
    """Interroga HNSW/coseno e converte la distanza in similarità."""
    if top_k <= 0:
        raise ValueError("top_k deve essere maggiore di zero")
    if not query_embedding or not all(math.isfinite(value) for value in query_embedding):
        raise ValueError("query_embedding deve essere un vettore finito non vuoto")
    if max_per_source is not None and max_per_source <= 0:
        raise ValueError("max_per_source deve essere positivo")
    if oversample_factor <= 0:
        raise ValueError("oversample_factor deve essere positivo")

    available = int(collection.count())
    if available == 0:
        return []
    requested = min(
        top_k if max_per_source is None else top_k * oversample_factor,
        available,
    )

    while True:
        result = collection.query(
            query_embeddings=[query_embedding],
            n_results=requested,
            include=["documents", "metadatas", "distances"],
        )
        ids = result["ids"][0]
        documents = result["documents"][0]
        metadatas = result["metadatas"][0]
        distances = result["distances"][0]
        raw_results = [
            {
                "rank": rank,
                "chunk_id": chunk_id,
                "distance": float(distance),
                "similarity": 1.0 - float(distance),
                "text": document,
                **metadata,
            }
            for rank, (chunk_id, document, metadata, distance) in enumerate(
                zip(ids, documents, metadatas, distances),
                start=1,
            )
        ]
        if max_per_source is None:
            return raw_results[:top_k]

        # Il contesto documentale può rendere vicini molti chunk della stessa
        # fonte. Se il primo campione non basta, allarghiamo progressivamente
        # la ricerca HNSW fino a riempire top_k o esaurire la collection.
        selected: list[dict[str, object]] = []
        source_counts: dict[str, int] = {}
        for item in raw_results:
            source = str(item.get("source", ""))
            if source_counts.get(source, 0) >= max_per_source:
                continue
            source_counts[source] = source_counts.get(source, 0) + 1
            selected.append(item)
            if len(selected) >= top_k:
                break
        if len(selected) >= top_k or requested >= available:
            for rank, item in enumerate(selected, start=1):
                item["rank"] = rank
            return selected
        requested = min(available, max(requested + 1, requested * 2))
