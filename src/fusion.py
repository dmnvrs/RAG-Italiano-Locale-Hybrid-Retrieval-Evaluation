"""Reciprocal Rank Fusion per combinare classifiche eterogenee.

RRF usa le posizioni, non i punteggi nativi: evita quindi di normalizzare o
sommare direttamente similarità coseno e score BM25.
"""

from __future__ import annotations

import math

def reciprocal_rank_fusion(
    rankings: dict[str, list[dict[str, object]]],
    *,
    weights: dict[str, float] | None = None,
    rrf_k: int = 60,
    top_k: int = 5,
) -> list[dict[str, object]]:
    """Fonde classifiche tramite somma pesata di 1 / (rrf_k + rank)."""
    if rrf_k < 0:
        raise ValueError("rrf_k non può essere negativo")
    if top_k <= 0:
        raise ValueError("top_k deve essere maggiore di zero")
    if not rankings:
        return []
    weights = weights or {}
    if any(
        not math.isfinite(float(weight)) or float(weight) < 0
        for weight in weights.values()
    ):
        raise ValueError("I pesi RRF devono essere finiti e non negativi")

    # Il dizionario accumula un solo record per chunk_id anche quando lo stesso
    # chunk compare in più retriever.
    fused: dict[str, dict[str, object]] = {}
    for retriever_name, results in rankings.items():
        retriever_weight = float(weights.get(retriever_name, 1.0))
        # Peso zero significa ramo disabilitato: i suoi candidati non devono
        # entrare nella lista (neppure con score zero) né raggiungere il reranker.
        if retriever_weight == 0.0:
            continue
        seen: set[str] = set()
        for position, result in enumerate(results, start=1):
            chunk_id = result.get("chunk_id")
            if not isinstance(chunk_id, str):
                raise ValueError("Ogni risultato deve contenere chunk_id")
            if chunk_id in seen:
                continue
            seen.add(chunk_id)

            rank = int(result.get("rank", position))
            if rank <= 0:
                raise ValueError("Il rank di un risultato deve essere positivo")
            # Un rango basso produce un contributo maggiore. rrf_k attenua la
            # differenza tra posizioni adiacenti.
            contribution = retriever_weight / (rrf_k + rank)
            if chunk_id not in fused:
                fused[chunk_id] = {
                    **result,
                    "rrf_score": 0.0,
                    "retriever_ranks": {},
                    "rrf_contributions": {},
                }

            item = fused[chunk_id]
            item["rrf_score"] = float(item["rrf_score"]) + contribution
            item["retriever_ranks"][retriever_name] = rank  # type: ignore[index]
            item["rrf_contributions"][retriever_name] = contribution  # type: ignore[index]

            # Conserva anche i punteggi diagnostici del secondo retriever.
            for field in ("similarity", "distance", "bm25_score"):
                if field in result:
                    item[field] = result[field]

    ordered = sorted(
        fused.values(),
        key=lambda item: (-float(item["rrf_score"]), str(item["chunk_id"])),
    )
    for rank, item in enumerate(ordered[:top_k], start=1):
        item["rank"] = rank
    return ordered[:top_k]
