"""Composizione del retrieval ibrido: vector + BM25 + RRF."""

from __future__ import annotations

from typing import Any

from .bm25_retriever import BM25Retriever
from .fusion import reciprocal_rank_fusion
from .vector_store import search_collection


def hybrid_search(
    question: str,
    query_embedding: list[float],
    collection: Any,
    chunks: list[dict[str, object]],
    *,
    candidate_k: int = 20,
    final_k: int = 5,
    rrf_k: int = 60,
) -> tuple[
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
]:
    """Esegue i due retriever e restituisce lista fusa e liste originali."""
    # I candidati vengono raccolti separatamente; soltanto dopo si applica RRF.
    vector_results = search_collection(
        collection,
        query_embedding,
        top_k=candidate_k,
        max_per_source=3,
    )
    bm25_results = BM25Retriever(chunks).search(
        question,
        top_k=candidate_k,
        max_per_source=3,
    )
    fused_results = reciprocal_rank_fusion(
        {
            "vector": vector_results,
            "bm25": bm25_results,
        },
        rrf_k=rrf_k,
        top_k=final_k,
    )
    chunk_contexts = {
        str(chunk["chunk_id"]): str(chunk.get("document_context", ""))
        for chunk in chunks
    }
    for result in fused_results:
        result["document_context"] = chunk_contexts.get(str(result["chunk_id"]), "")
    return fused_results, vector_results, bm25_results
