"""Valuta retrieval e reranker con metriche metodologicamente distinte.

Il cross-encoder riordina tutti i candidati, non soltanto i primi cinque. In
questo modo il report conserva il rango completo e può stabilire senza ambiguità
se ogni domanda è migliorata, rimasta invariata oppure peggiorata.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

from src.adaptive_retriever import adaptive_fuse
from src.artifact_integrity import summarize_records, validate_questions
from src.bm25_retriever import BM25Retriever
from src.embeddings import DEFAULT_MODEL, embed_query, load_chunks_jsonl, load_sentence_transformer
from src.evaluation import aggregate_metrics, query_metrics, relevant_ranks
from src.reranker import DEFAULT_RERANKER_MODEL, load_cross_encoder, rerank_results
from src.retrieval_config import RetrievalConfig
from src.tuned_retriever import tuned_search
from src.vector_store import create_persistent_client, get_collection, search_collection


def percentile(values: list[float], fraction: float) -> float:
    """Calcola un percentile con interpolazione lineare."""
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def main() -> None:
    """Calcola qualità, variazioni di rango e latenza, poi salva il report."""
    parser = argparse.ArgumentParser(description="Valutazione completa del reranker.")
    parser.add_argument("--questions", type=Path, default=Path("artifacts/smoke/questions.json"))
    parser.add_argument("--chunks", type=Path, default=Path("artifacts/smoke/chunks.jsonl"))
    parser.add_argument("--database", type=Path, default=Path("artifacts/smoke/chroma_db"))
    parser.add_argument("--collection", default="rag_smoke")
    parser.add_argument("--embedding-model", default=DEFAULT_MODEL)
    parser.add_argument("--reranker-model", default=DEFAULT_RERANKER_MODEL)
    parser.add_argument("--config", type=Path, default=Path("artifacts/smoke/retrieval_config.json"))
    parser.add_argument(
        "--retriever",
        choices=("adaptive", "tuned"),
        default="adaptive",
        help="adaptive usa routing exact/semantic; tuned usa la configurazione salvata.",
    )
    parser.add_argument("--candidate-k", type=int, default=50)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--allow-unreviewed", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("artifacts/smoke/reranker_report.json"))
    args = parser.parse_args()

    questions = json.loads(args.questions.read_text(encoding="utf-8"))
    if not args.allow_unreviewed:
        questions = [item for item in questions if item.get("approved") is True]
    if not questions:
        raise SystemExit("Nessuna domanda approvata da valutare")

    if args.candidate_k <= 0 or args.rrf_k < 0:
        raise SystemExit("candidate-k deve essere > 0 e rrf-k >= 0")

    config = RetrievalConfig.load(args.config) if args.retriever == "tuned" else None
    candidate_k = config.candidate_k if config is not None else args.candidate_k
    candidate_config = (
        replace(config, final_k=candidate_k) if config is not None else None
    )
    chunks = load_chunks_jsonl(args.chunks)
    chunk_summary = summarize_records(chunks, require_embeddings=False)
    validate_questions(args.questions, chunk_summary)
    if config is not None:
        config.validate_provenance(
            embedding_model=args.embedding_model,
            corpus_fingerprint=chunk_summary.corpus_fingerprint,
            chunk_count=chunk_summary.count,
        )
    bm25 = BM25Retriever(chunks)
    chunk_lookup = {str(chunk["chunk_id"]): chunk for chunk in chunks}
    encoder = (
        load_sentence_transformer(args.embedding_model)
        if config is None or config.vector_weight > 0
        else None
    )
    reranker = load_cross_encoder(args.reranker_model)
    collection = get_collection(
        create_persistent_client(args.database),
        args.collection,
        expected_count=chunk_summary.count,
        expected_model=args.embedding_model,
        expected_fingerprint=chunk_summary.corpus_fingerprint,
    )

    cutoffs = tuple(sorted({1, 3, args.top_k, candidate_k}))
    retrieval_evaluations: list[dict[str, float]] = []
    reranked_evaluations: list[dict[str, float]] = []
    details: list[dict[str, object]] = []
    latencies: list[float] = []
    movements: Counter[str] = Counter()

    for number, item in enumerate(questions, start=1):
        question = str(item["question"])
        query_vector = embed_query(question, encoder) if encoder is not None else None
        if args.retriever == "tuned":
            assert candidate_config is not None
            candidates = tuned_search(
                question,
                query_vector,
                collection,
                chunks,
                candidate_config,
                bm25_retriever=bm25,
                chunk_lookup=chunk_lookup,
            )
        else:
            vector_results = search_collection(
                collection,
                query_vector,  # type: ignore[arg-type]
                top_k=candidate_k,
                max_per_source=3,
            )
            bm25_results = bm25.search(
                question,
                top_k=candidate_k,
                max_per_source=3,
            )
            candidates, _ = adaptive_fuse(
                question,
                chunks,
                vector_results,
                bm25_results,
                chunk_lookup=chunk_lookup,
                candidate_k=candidate_k,
                final_k=candidate_k,
                rrf_k=args.rrf_k,
            )

        # Vengono riordinati tutti i candidati. Soltanto ask_reranked.py taglia
        # poi la classifica ai top-k necessari per costruire il contesto.
        started = time.perf_counter()
        reranked_all = (
            rerank_results(
                question,
                candidates,
                reranker,
                top_k=len(candidates),
                batch_size=args.batch_size,
            )
            if candidates
            else []
        )
        elapsed = time.perf_counter() - started
        latencies.append(elapsed)

        retrieval_eval = query_metrics(candidates, item, cutoffs=cutoffs)
        reranked_eval = query_metrics(reranked_all, item, cutoffs=cutoffs)
        retrieval_evaluations.append(retrieval_eval)
        reranked_evaluations.append(reranked_eval)

        before_ranks = relevant_ranks(candidates, item)
        after_ranks = relevant_ranks(reranked_all, item)
        before = before_ranks[0] if before_ranks else None
        after = after_ranks[0] if after_ranks else None
        if before is None and after is None:
            movement = "not_retrieved"
        elif before is None:
            movement = "improved"
        elif after is None:
            movement = "worsened"
        elif after < before:
            movement = "improved"
        elif after > before:
            movement = "worsened"
        else:
            movement = "unchanged"
        movements[movement] += 1

        details.append(
            {
                "question_id": item["question_id"],
                "category": item.get("category", "uncategorized"),
                "retrieval_rank": before,
                "reranked_rank": after,
                "rank_delta": None if before is None or after is None else before - after,
                "movement": movement,
                "rerank_seconds": elapsed,
            }
        )
        print(f"[{number}/{len(questions)}] {item['question_id']} ({elapsed:.3f}s)")

    categories = sorted({str(item["category"]) for item in details})
    metrics_by_category: dict[str, dict[str, dict[str, float]]] = {}
    for category in categories:
        indexes = [
            index for index, item in enumerate(details)
            if item["category"] == category
        ]
        metrics_by_category[category] = {
            "retrieval_candidates": aggregate_metrics(
                [retrieval_evaluations[index] for index in indexes]
            ),
            "reranked": aggregate_metrics(
                [reranked_evaluations[index] for index in indexes]
            ),
        }

    warm_latencies = latencies[1:] if len(latencies) > 1 else latencies
    valid_deltas = [
        float(item["rank_delta"])
        for item in details
        if item["rank_delta"] is not None
    ]
    report = {
        "question_count": len(questions),
        "retrieval_strategy": args.retriever,
        "candidate_k": candidate_k,
        "final_k": args.top_k,
        "reranker_model": args.reranker_model,
        "metric_note": (
            "Hit@k indica almeno un rilevante; Recall@k indica la quota di tutti "
            "i rilevanti annotati; nDCG@k valuta l'ordinamento. I cutoff usano "
            "le posizioni reali dei chunk; una stessa fonte è rilevante una sola "
            "volta ma i suoi chunk duplicati continuano a occupare posizioni."
        ),
        "metrics": {
            "retrieval_candidates": aggregate_metrics(retrieval_evaluations),
            "reranked": aggregate_metrics(reranked_evaluations),
        },
        "metrics_by_category": metrics_by_category,
        "rank_movements": {
            **dict(movements),
            "mean_rank_improvement": statistics.mean(valid_deltas)
            if valid_deltas else 0.0,
        },
        "latency_seconds": {
            # Il modello è già caricato: questa è la prima inferenza, non il
            # tempo di avvio completo del processo.
            "first_inference": latencies[0],
            "warm_mean": statistics.mean(warm_latencies),
            "warm_p50": percentile(warm_latencies, 0.50),
            "warm_p95": percentile(warm_latencies, 0.95),
            "warm_throughput_queries_per_second": (
                1.0 / statistics.mean(warm_latencies) if warm_latencies else 0.0
            ),
        },
        "details": details,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\nRISULTATI")
    for name, metrics in report["metrics"].items():
        print(f"{name}: {metrics}")
    print(f"Movimenti di rango: {report['rank_movements']}")
    print(f"Latenza: {report['latency_seconds']}")
    print(f"Report: {args.output.resolve()}")


if __name__ == "__main__":
    main()
