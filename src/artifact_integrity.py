"""Impronte e controlli di coerenza per gli artefatti della pipeline."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from .embeddings import iter_chunks_jsonl


FINGERPRINT_FIELDS = (
    "chunk_id",
    "document_id",
    "source",
    "chunk_index",
    "start_char",
    "end_char",
    "text",
    "document_context",
)


@dataclass(frozen=True)
class ArtifactSummary:
    """Informazioni sufficienti a confrontare chunk, embedding e indice."""

    count: int
    corpus_fingerprint: str
    chunk_ids: frozenset[str]
    sources: frozenset[str]
    embedding_model: str | None = None
    embedding_dimension: int | None = None


def summarize_records(
    records: Iterable[dict[str, object]],
    *,
    require_embeddings: bool,
    label: str = "record",
) -> ArtifactSummary:
    """Riassume un iterable di record e produce una SHA-256 deterministica."""
    digest = hashlib.sha256()
    ids: set[str] = set()
    sources: set[str] = set()
    models: set[str] = set()
    dimensions: set[int] = set()
    count = 0

    for record in records:
        chunk_id = str(record["chunk_id"])
        if chunk_id in ids:
            raise ValueError(f"chunk_id duplicato in {label}: {chunk_id}")
        ids.add(chunk_id)
        source = str(record.get("source", ""))
        if not source:
            raise ValueError(f"source mancante per {chunk_id}")
        sources.add(source)

        canonical = {field: record.get(field) for field in FINGERPRINT_FIELDS}
        digest.update(
            json.dumps(
                canonical,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        )
        digest.update(b"\n")
        count += 1

        if require_embeddings:
            model = record.get("embedding_model")
            dimension = record.get("embedding_dimension")
            vector = record.get("embedding")
            if not isinstance(model, str) or not model:
                raise ValueError(f"embedding_model mancante per {chunk_id}")
            if not isinstance(dimension, int) or dimension <= 0:
                raise ValueError(f"embedding_dimension non valida per {chunk_id}")
            if not isinstance(vector, list) or len(vector) != dimension:
                raise ValueError(f"embedding non coerente per {chunk_id}")
            models.add(model)
            dimensions.add(dimension)

    if count == 0:
        raise ValueError(f"Artefatto vuoto: {label}")
    if require_embeddings and (len(models) != 1 or len(dimensions) != 1):
        raise ValueError("Il file mescola modelli o dimensioni di embedding")
    return ArtifactSummary(
        count=count,
        corpus_fingerprint=digest.hexdigest(),
        chunk_ids=frozenset(ids),
        sources=frozenset(sources),
        embedding_model=next(iter(models)) if models else None,
        embedding_dimension=next(iter(dimensions)) if dimensions else None,
    )


def scan_jsonl(path: Path, *, require_embeddings: bool) -> ArtifactSummary:
    """Scansiona un JSONL in streaming e produce una SHA-256 deterministica."""
    return summarize_records(
        iter_chunks_jsonl(path),
        require_embeddings=require_embeddings,
        label=str(path),
    )


def validate_questions(path: Path, chunks: ArtifactSummary) -> int:
    """Verifica formato, ID unici e riferimenti al corpus delle domande."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset domande non trovato: {path}")
    questions = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(questions, list) or not questions:
        raise ValueError("Il dataset delle domande deve essere una lista non vuota")

    seen_question_ids: set[str] = set()
    for item in questions:
        if not isinstance(item, dict):
            raise ValueError("Ogni domanda deve essere un oggetto JSON")
        question_id = str(item.get("question_id", ""))
        question = str(item.get("question", "")).strip()
        if not question_id or not question:
            raise ValueError("Ogni domanda richiede question_id e testo")
        if question_id in seen_question_ids:
            raise ValueError(f"question_id duplicato: {question_id}")
        seen_question_ids.add(question_id)

        expected_sources = {str(value) for value in item.get("relevant_sources", [])}
        if item.get("expected_source"):
            expected_sources.add(str(item["expected_source"]))
        missing_sources = expected_sources - chunks.sources
        if missing_sources:
            raise ValueError(
                f"{question_id} riferisce fonti assenti: "
                + ", ".join(sorted(missing_sources))
            )
        expected_chunks = {str(value) for value in item.get("relevant_chunk_ids", [])}
        missing_chunks = expected_chunks - chunks.chunk_ids
        if missing_chunks:
            raise ValueError(
                f"{question_id} riferisce chunk assenti: "
                + ", ".join(sorted(missing_chunks))
            )
        if not expected_sources and not expected_chunks:
            raise ValueError(f"{question_id} non contiene annotazioni di rilevanza")
    return len(questions)
