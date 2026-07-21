"""Ricerca automatica dei parametri BM25/vector/RRF.

Le classifiche native vengono calcolate una volta per domanda e riutilizzate
durante la grid search. La configurazione migliore viene scelta sul train set
e riportata anche su una partizione di validazione deterministica.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

from src.bm25_retriever import BM25Retriever
from src.artifact_integrity import summarize_records, validate_questions
from src.embeddings import (
    DEFAULT_MODEL,
    embed_query,
    load_chunks_jsonl,
    load_sentence_transformer,
)
from src.evaluation import aggregate_metrics, query_metrics
from src.fusion import reciprocal_rank_fusion
from src.retrieval_config import RetrievalConfig
from src.vector_store import create_persistent_client, get_collection, search_collection


def parse_number_list(value: str, cast: type) -> list:
    """Converte una lista separata da virgole nei valori della grid search."""
    return [cast(item.strip()) for item in value.split(",") if item.strip()]


def parse_args() -> argparse.Namespace:
    """Espone dataset, indice, griglia, split e destinazione."""
    parser = argparse.ArgumentParser(description="Auto-tuning del retrieval.")
    parser.add_argument(
        "--questions",
        type=Path,
        default=Path("artifacts/smoke/questions.json"),
    )
    parser.add_argument("--chunks", type=Path, default=Path("artifacts/smoke/chunks.jsonl"))
    parser.add_argument("--database", type=Path, default=Path("artifacts/smoke/chroma_db"))
    parser.add_argument("--collection", default="rag_smoke")
    parser.add_argument("--embedding-model", default=DEFAULT_MODEL)
    parser.add_argument("--vector-weights", default="0,0.5,1,2,3")
    parser.add_argument("--bm25-weights", default="0,0.5,1,2,3")
    parser.add_argument("--rrf-values", default="10,30,60,100")
    parser.add_argument("--candidate-values", default="10,20,50")
    parser.add_argument("--validation-percent", type=int, default=30)
    parser.add_argument(
        "--split-strategy",
        choices=("document", "question"),
        default="document",
        help="Con document, tutte le domande della stessa fonte restano insieme.",
    )
    parser.add_argument("--allow-unreviewed", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/smoke/retrieval_config.json"),
    )
    return parser.parse_args()


def is_validation(group_id: str, percent: int) -> bool:
    """Assegna stabilmente un intero gruppo alla validazione tramite hash."""
    bucket = int(hashlib.sha256(group_id.encode()).hexdigest()[:8], 16) % 100
    return bucket < percent


def relevant_sources_for_item(
    item: dict[str, object],
    chunk_to_source: dict[str, str],
) -> set[str]:
    """Ricava tutte le fonti collegate a una domanda o ai suoi chunk."""
    sources = {str(value) for value in item.get("relevant_sources", [])}
    if item.get("expected_source"):
        sources.add(str(item["expected_source"]))
    for chunk_id in item.get("relevant_chunk_ids", []):
        source = chunk_to_source.get(str(chunk_id))
        if source:
            sources.add(source)
    return sources


def connected_split_flags(
    questions: list[dict[str, object]],
    chunks: list[dict[str, object]],
    *,
    validation_percent: int,
) -> list[bool]:
    """Assegna componenti con fonti connesse interamente a una partizione.

    Una domanda multi-documento unisce tutte le sue fonti. Di conseguenza una
    query singola relativa a una di esse non può finire nella partizione
    opposta, eliminando il leakage presente nello split per lista di fonti.
    """
    chunk_to_source = {
        str(chunk["chunk_id"]): str(chunk["source"])
        for chunk in chunks
        if chunk.get("chunk_id") and chunk.get("source")
    }
    parent: dict[str, str] = {}

    def find(value: str) -> str:
        parent.setdefault(value, value)
        if parent[value] != value:
            parent[value] = find(parent[value])
        return parent[value]

    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root == right_root:
            return
        # La radice lessicograficamente minore rende il risultato deterministico.
        first, second = sorted((left_root, right_root))
        parent[second] = first

    item_sources = [relevant_sources_for_item(item, chunk_to_source) for item in questions]
    for sources in item_sources:
        ordered = sorted(sources)
        for source in ordered:
            find(source)
        for source in ordered[1:]:
            union(ordered[0], source)

    flags: list[bool] = []
    for item, sources in zip(questions, item_sources):
        if sources:
            group_id = find(min(sources))
        else:
            group_id = f"question:{item['question_id']}"
        flags.append(is_validation(group_id, validation_percent))
    return flags


def assert_disjoint_sources(
    train: list[dict[str, object]],
    validation: list[dict[str, object]],
    chunks: list[dict[str, object]],
) -> None:
    """Interrompe il tuning se una fonte compare in entrambe le partizioni."""
    chunk_to_source = {
        str(chunk["chunk_id"]): str(chunk["source"])
        for chunk in chunks
        if chunk.get("chunk_id") and chunk.get("source")
    }
    train_sources = set().union(
        *(relevant_sources_for_item(item, chunk_to_source) for item in train)
    )
    validation_sources = set().union(
        *(relevant_sources_for_item(item, chunk_to_source) for item in validation)
    )
    overlap = train_sources & validation_sources
    if overlap:
        raise ValueError(
            "Leakage tra train e validation; fonti condivise: "
            + ", ".join(sorted(overlap)[:10])
        )


def score_configuration(
    cached: list[dict[str, object]],
    *,
    vector_weight: float,
    bm25_weight: float,
    rrf_k: int,
    candidate_k: int,
) -> tuple[float, dict[str, float]]:
    """Valuta una configurazione sulle classifiche memorizzate."""
    evaluations: list[dict[str, float]] = []
    evaluations_by_category: dict[str, list[dict[str, float]]] = {}
    for item in cached:
        fused = reciprocal_rank_fusion(
            {
                "vector": item["vector_results"][:candidate_k],
                "bm25": item["bm25_results"][:candidate_k],
            },
            weights={"vector": vector_weight, "bm25": bm25_weight},
            rrf_k=rrf_k,
            top_k=candidate_k,
        )
        evaluation = query_metrics(fused, item)
        evaluations.append(evaluation)
        category = str(item.get("category", "uncategorized"))
        evaluations_by_category.setdefault(category, []).append(evaluation)
    metrics = aggregate_metrics(evaluations)
    # Ogni categoria pesa allo stesso modo, indipendentemente dal numero di
    # domande contenute. Questo impedisce alle query exact di dominare tuning e
    # nascondere una configurazione debole sulle query semantiche.
    category_metrics = [
        aggregate_metrics(category_evaluations)
        for category_evaluations in evaluations_by_category.values()
    ]
    macro_mrr = sum(item["mrr"] for item in category_metrics) / len(category_metrics)
    macro_recall = (
        sum(item["recall@5"] for item in category_metrics) / len(category_metrics)
    )
    macro_ndcg = (
        sum(item["ndcg@5"] for item in category_metrics) / len(category_metrics)
    )
    objective = 0.4 * macro_mrr + 0.3 * macro_recall + 0.3 * macro_ndcg
    metrics["category_macro_mrr"] = macro_mrr
    metrics["category_macro_recall@5"] = macro_recall
    metrics["category_macro_ndcg@5"] = macro_ndcg
    metrics["category_balanced_objective"] = objective
    return objective, metrics


def main() -> None:
    """Calcola le baseline, esplora la griglia e salva il vincitore."""
    args = parse_args()
    if not 1 <= args.validation_percent <= 50:
        raise SystemExit("validation-percent deve essere compreso tra 1 e 50")

    questions = json.loads(args.questions.read_text(encoding="utf-8"))
    if not args.allow_unreviewed:
        questions = [item for item in questions if item.get("approved") is True]
    if len(questions) < 10:
        raise SystemExit(
            "Servono almeno 10 domande approvate. Revisionare il dataset oppure "
            "usare --allow-unreviewed soltanto per una prova preliminare."
        )

    chunks = load_chunks_jsonl(args.chunks)
    chunk_summary = summarize_records(chunks, require_embeddings=False)
    validate_questions(args.questions, chunk_summary)
    bm25 = BM25Retriever(chunks)
    encoder = load_sentence_transformer(args.embedding_model)
    collection = get_collection(
        create_persistent_client(args.database),
        args.collection,
        expected_count=chunk_summary.count,
        expected_model=args.embedding_model,
        expected_fingerprint=chunk_summary.corpus_fingerprint,
    )
    candidate_values = parse_number_list(args.candidate_values, int)
    vector_weights = parse_number_list(args.vector_weights, float)
    bm25_weights = parse_number_list(args.bm25_weights, float)
    rrf_values = parse_number_list(args.rrf_values, int)
    if not candidate_values or any(value < 5 for value in candidate_values):
        raise SystemExit("candidate-values deve contenere interi >= 5")
    if not rrf_values or any(value < 0 for value in rrf_values):
        raise SystemExit("rrf-values deve contenere interi >= 0")
    if (
        not vector_weights
        or not bm25_weights
        or any(not math.isfinite(value) or value < 0 for value in vector_weights + bm25_weights)
    ):
        raise SystemExit("I pesi devono essere finiti, non negativi e non vuoti")
    max_candidates = max(candidate_values)

    if args.split_strategy == "document":
        validation_flags = connected_split_flags(
            questions,
            chunks,
            validation_percent=args.validation_percent,
        )
    else:
        validation_flags = [
            is_validation(str(item["question_id"]), args.validation_percent)
            for item in questions
        ]

    cached: list[dict[str, object]] = []
    for number, (item, validation_flag) in enumerate(
        zip(questions, validation_flags),
        start=1,
    ):
        question = str(item["question"])
        vector = search_collection(
            collection,
            embed_query(question, encoder),
            top_k=max_candidates,
            max_per_source=3,
        )
        lexical = bm25.search(question, top_k=max_candidates, max_per_source=3)
        cached.append(
            {
                **item,
                "vector_results": vector,
                "bm25_results": lexical,
                "validation": validation_flag,
            }
        )
        print(f"[{number}/{len(questions)}] {item['question_id']}")

    train = [item for item in cached if not item["validation"]]
    validation = [item for item in cached if item["validation"]]
    if not train or not validation:
        raise SystemExit("Lo split ha prodotto una partizione vuota")
    if args.split_strategy == "document":
        assert_disjoint_sources(train, validation, chunks)

    best: tuple[float, tuple[float, float, int, int], dict[str, float]] | None = None
    # RRF dipende dal rapporto tra i pesi, non dalla scala assoluta. La
    # normalizzazione elimina combinazioni equivalenti come (0.5, 0.5) e (1, 1).
    weight_pairs = {
        (vector / (vector + lexical), lexical / (vector + lexical))
        for vector, lexical in itertools.product(vector_weights, bm25_weights)
        if vector > 0 or lexical > 0
    }
    combinations = [
        combo
        for combo in itertools.product(
            sorted(weight_pairs),
            rrf_values,
            candidate_values,
        )
    ]
    for weight_pair, rrf_k, candidate_k in combinations:
        vector_weight, bm25_weight = weight_pair
        objective, metrics = score_configuration(
            train,
            vector_weight=vector_weight,
            bm25_weight=bm25_weight,
            rrf_k=rrf_k,
            candidate_k=candidate_k,
        )
        key = (
            objective,
            -candidate_k,
            -rrf_k,
            -abs(vector_weight - bm25_weight),
            vector_weight,
        )
        best_key = (
            best[0],
            -best[1][3],
            -best[1][2],
            -abs(best[1][0] - best[1][1]),
            best[1][0],
        ) if best is not None else None
        if best is None or key > best_key:
            best = (
                objective,
                (vector_weight, bm25_weight, rrf_k, candidate_k),
                metrics,
            )

    assert best is not None
    _, (vector_weight, bm25_weight, rrf_k, candidate_k), train_metrics = best
    validation_score, validation_metrics = score_configuration(
        validation,
        vector_weight=vector_weight,
        bm25_weight=bm25_weight,
        rrf_k=rrf_k,
        candidate_k=candidate_k,
    )
    config = RetrievalConfig(
        vector_weight=vector_weight,
        bm25_weight=bm25_weight,
        rrf_k=rrf_k,
        candidate_k=candidate_k,
        final_k=5,
        validation_score=validation_score,
        embedding_model=args.embedding_model,
        corpus_fingerprint=chunk_summary.corpus_fingerprint,
        chunk_count=chunk_summary.count,
    )
    config.save(args.output)

    print("\nCONFIGURAZIONE SELEZIONATA")
    print(json.dumps(json.loads(args.output.read_text()), indent=2))
    print(f"Train: {train_metrics}")
    print(f"Validation: {validation_metrics}")
    print(f"Split utilizzato: {args.split_strategy}")
    print(f"File: {args.output.resolve()}")


if __name__ == "__main__":
    main()
