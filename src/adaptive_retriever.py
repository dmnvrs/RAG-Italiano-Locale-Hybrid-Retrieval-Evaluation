"""Retriever adattivo per query esatte e semantiche.

Le query con un identificativo ricevono più peso da BM25 e, soprattutto, i
chunk che contengono davvero il codice vengono anteposti. Nella baseline
attuale, le query descrittive usano invece il solo ramo vettoriale; questa
scelta va rivalutata su un dataset annotato appartenente al corpus reale.
"""

from __future__ import annotations

from typing import Any

from .bm25_retriever import BM25Retriever
from .fusion import reciprocal_rank_fusion
from .query_router import classify_query, contains_identifier
from .vector_store import search_collection


def adaptive_fuse(
    question: str,
    chunks: list[dict[str, object]],
    vector_results: list[dict[str, object]],
    bm25_results: list[dict[str, object]],
    *,
    chunk_lookup: dict[str, dict[str, object]] | None = None,
    candidate_k: int = 20,
    final_k: int = 5,
    rrf_k: int = 60,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Applica routing e fusione a due classifiche già calcolate."""
    route = classify_query(question)
    identifiers = list(route["identifiers"])
    lookup = chunk_lookup or {
        str(chunk["chunk_id"]): chunk
        for chunk in chunks
    }
    exact_chunk_ids = {
        str(chunk["chunk_id"])
        for chunk in lookup.values()
        if contains_identifier(
            f"{chunk.get('source', '')}\n{chunk.get('text', '')}",
            identifiers,
        )
    } if identifiers else set()

    # Se il codice esiste realmente nel corpus, BM25 è più affidabile per
    # distinguerlo da codici quasi identici. Se non esiste, evitiamo il boost.
    has_exact_match = bool(exact_chunk_ids)
    weights = (
        {"vector": 0.5, "bm25": 3.0}
        if route["query_type"] == "exact" and has_exact_match
        # Per le domande descrittive la baseline sicura è il ramo semantico:
        # sul benchmark separato BM25 riduceva il recall di questa categoria.
        # Non è una rimozione globale di BM25: il router lo mantiene dominante
        # nelle query exact. Pesi differenti possono essere scelti dal tuner su
        # un dataset reale annotato.
        else {"vector": 1.0, "bm25": 0.0}
    )
    fused = reciprocal_rank_fusion(
        {"vector": vector_results, "bm25": bm25_results},
        weights=weights,
        rrf_k=rrf_k,
        top_k=candidate_k,
    )

    for result in fused:
        result["exact_match"] = result["chunk_id"] in exact_chunk_ids
        source_chunk = lookup.get(str(result["chunk_id"]), {})
        result["document_context"] = str(
            source_chunk.get("document_context", "")
        )

    # La corrispondenza letterale dell'identificativo prevale sul punteggio
    # aggregato. All'interno dei due gruppi resta valido l'ordinamento RRF.
    fused.sort(
        key=lambda result: (
            not bool(result["exact_match"]),
            -float(result["rrf_score"]),
            str(result["chunk_id"]),
        )
    )
    if len(identifiers) > 1:
        # Una domanda che nomina più documenti richiede copertura: evitiamo che
        # più chunk del primo file occupino tutto il contesto disponibile.
        selected = []
        selected_sources: set[str] = set()
        for result in fused:
            source = str(result.get("source", ""))
            if source in selected_sources:
                continue
            selected_sources.add(source)
            selected.append(result)
            if len(selected) >= final_k:
                break
    else:
        selected = fused[:final_k]
    for rank, result in enumerate(selected, start=1):
        result["rank"] = rank

    diagnostics = {
        **route,
        "weights": weights,
        "exact_match_count": len(exact_chunk_ids),
        "vector_results": vector_results,
        "bm25_results": bm25_results,
    }
    return selected, diagnostics


def adaptive_search(
    question: str,
    query_embedding: list[float],
    collection: Any,
    chunks: list[dict[str, object]],
    *,
    candidate_k: int = 20,
    final_k: int = 5,
    rrf_k: int = 60,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Esegue routing, retrieval e fusione restituendo anche la diagnosi."""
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
    return adaptive_fuse(
        question,
        chunks,
        vector_results,
        bm25_results,
        chunk_lookup=None,
        candidate_k=candidate_k,
        final_k=final_k,
        rrf_k=rrf_k,
    )
