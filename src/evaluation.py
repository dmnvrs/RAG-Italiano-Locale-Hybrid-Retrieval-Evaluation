"""Metriche corrette per valutare classifiche di retrieval.

Hit@k misura se almeno un rilevante compare nei primi k. Recall@k misura invece
la quota di tutti gli elementi rilevanti recuperata. Il formato storico
``expected_source`` resta supportato; i nuovi dataset possono annotare più
``relevant_sources`` oppure più ``relevant_chunk_ids``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable


def first_relevant_rank(
    results: list[dict[str, object]],
    expected_source: str,
) -> int | None:
    """Compatibilità: restituisce il primo rango della singola fonte attesa."""
    for position, result in enumerate(results, start=1):
        if result.get("source") == expected_source:
            return position
    return None


def _relevance_definition(item: dict[str, object]) -> tuple[str, set[str]]:
    """Estrae il campo e gli identificatori rilevanti annotati."""
    chunk_ids = {str(value) for value in item.get("relevant_chunk_ids", [])}
    if chunk_ids:
        return "chunk_id", chunk_ids
    sources = {str(value) for value in item.get("relevant_sources", [])}
    if sources:
        return "source", sources
    expected_source = item.get("expected_source")
    if expected_source:
        return "source", {str(expected_source)}
    raise ValueError(
        "La domanda deve contenere expected_source, relevant_sources "
        "oppure relevant_chunk_ids"
    )


def relevant_ranks(
    results: list[dict[str, object]],
    item: dict[str, object],
) -> list[int]:
    """Restituisce i ranghi reali senza contare due volte la stessa risposta.

    I duplicati occupano comunque una posizione nella classifica: è ciò che
    accade nel RAG quando il contesto viene tagliato ai primi ``k`` chunk. In
    questo modo una fonte al sesto posto non può diventare artificialmente la
    seconda soltanto perché i risultati precedenti provengono dallo stesso
    documento.
    """
    field, relevant = _relevance_definition(item)
    seen_relevant: set[str] = set()
    ranks: list[int] = []
    for position, result in enumerate(results, start=1):
        identifier = str(result.get(field, ""))
        if (
            not identifier
            or identifier not in relevant
            or identifier in seen_relevant
        ):
            continue
        seen_relevant.add(identifier)
        ranks.append(position)
    return ranks


def query_metrics(
    results: list[dict[str, object]],
    item: dict[str, object],
    *,
    cutoffs: Iterable[int] = (1, 3, 5),
) -> dict[str, float]:
    """Calcola le principali metriche di ranking per una domanda.

    Oltre a Hit, Recall, MRR e nDCG vengono pubblicate Precision e F1 ai
    diversi cutoff. ``average_precision`` considera invece l'intera classifica
    ricevuta ed è particolarmente informativa per domande con più fonti
    rilevanti. La media di questo valore fra le query corrisponde alla MAP.
    """
    _, relevant = _relevance_definition(item)
    ranks = relevant_ranks(results, item)
    first_rank = ranks[0] if ranks else None
    metrics: dict[str, float] = {
        "mrr": 0.0 if first_rank is None else 1.0 / first_rank,
    }
    precision_sum = 0.0
    for relevant_number, rank in enumerate(ranks, start=1):
        precision_sum += relevant_number / rank
    metrics["average_precision"] = precision_sum / len(relevant)
    for cutoff in cutoffs:
        retrieved = sum(rank <= cutoff for rank in ranks)
        precision = retrieved / cutoff
        recall = retrieved / len(relevant)
        metrics[f"hit@{cutoff}"] = float(retrieved > 0)
        metrics[f"precision@{cutoff}"] = precision
        metrics[f"recall@{cutoff}"] = recall
        metrics[f"f1@{cutoff}"] = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        dcg = sum(
            1.0 / math.log2(rank + 1)
            for rank in ranks
            if rank <= cutoff
        )
        ideal_count = min(len(relevant), cutoff)
        ideal_dcg = sum(
            1.0 / math.log2(rank + 1)
            for rank in range(1, ideal_count + 1)
        )
        metrics[f"ndcg@{cutoff}"] = dcg / ideal_dcg if ideal_dcg else 0.0
    return metrics


def aggregate_metrics(
    evaluations: list[dict[str, float]],
) -> dict[str, float]:
    """Calcola la media macro delle metriche fra tutte le domande."""
    if not evaluations:
        return {}
    aggregated = {
        key: sum(values[key] for values in evaluations) / len(evaluations)
        for key in evaluations[0]
    }
    # MAP è il nome standard della media dell'Average Precision per query.
    if "average_precision" in aggregated:
        aggregated["map"] = aggregated["average_precision"]
    return aggregated


def rank_metrics(
    ranks: list[int | None],
    *,
    cutoffs: Iterable[int] = (1, 3, 5),
) -> dict[str, float]:
    """Valuta il primo rilevante quando esiste una sola risposta annotata."""
    total = len(ranks)
    metrics = {f"hit@{cutoff}": 0.0 for cutoff in cutoffs}
    metrics["mrr"] = 0.0
    if total == 0:
        return metrics
    for cutoff in cutoffs:
        metrics[f"hit@{cutoff}"] = (
            sum(rank is not None and rank <= cutoff for rank in ranks) / total
        )
    metrics["mrr"] = (
        sum(1.0 / rank for rank in ranks if rank is not None) / total
    )
    return metrics


# Alias temporaneo per non rompere import esterni; restituisce comunque Hit@k.
retrieval_metrics = rank_metrics
