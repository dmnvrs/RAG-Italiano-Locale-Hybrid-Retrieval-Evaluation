"""Retriever generico guidato dalla configurazione scelta automaticamente."""

from __future__ import annotations

from typing import Any

from .bm25_retriever import BM25Retriever
from .fusion import reciprocal_rank_fusion
from .retrieval_config import RetrievalConfig
from .vector_store import search_collection


def tuned_search(
    question: str,
    query_embedding: list[float] | None,
    collection: Any,
    chunks: list[dict[str, object]],
    config: RetrievalConfig,
    *,
    bm25_retriever: BM25Retriever | None = None,
    chunk_lookup: dict[str, dict[str, object]] | None = None,
) -> list[dict[str, object]]:
    """Applica vector, BM25 e Weighted RRF con parametri appresi."""
    rankings: dict[str, list[dict[str, object]]] = {}
    if config.vector_weight > 0:
        if query_embedding is None:
            raise ValueError("La ricerca vettoriale attiva richiede query_embedding")
        rankings["vector"] = search_collection(
            collection,
            query_embedding,
            top_k=config.candidate_k,
            max_per_source=3,
        )
    if config.bm25_weight > 0:
        # Nei benchmark il chiamante costruisce BM25 una volta e lo riutilizza;
        # per una singola domanda resta disponibile la costruzione automatica.
        bm25 = bm25_retriever or BM25Retriever(chunks)
        rankings["bm25"] = bm25.search(
            question,
            top_k=config.candidate_k,
            max_per_source=3,
        )
    fused = reciprocal_rank_fusion(
        rankings,
        weights={
            "vector": config.vector_weight,
            "bm25": config.bm25_weight,
        },
        rrf_k=config.rrf_k,
        top_k=config.final_k,
    )
    lookup = chunk_lookup or {str(chunk["chunk_id"]): chunk for chunk in chunks}
    for result in fused:
        source_chunk = lookup.get(str(result["chunk_id"]), {})
        result["document_context"] = str(source_chunk.get("document_context", ""))
    return fused
