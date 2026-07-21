"""Confronta vector search, BM25, RRF e retrieval adattivo.

Supporta sia domande con una sola fonte sia annotazioni multi-documento. Il
report include qualità del ranking, risultati per categoria e latenza delle
singole componenti. Il benchmark resta sintetico e non sostituisce un test set
umano costruito sui documenti reali.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from src.adaptive_retriever import adaptive_fuse
from src.artifact_integrity import summarize_records, validate_questions
from src.bm25_retriever import BM25Retriever
from src.embeddings import (
    DEFAULT_MODEL,
    embed_query,
    load_chunks_jsonl,
    load_sentence_transformer,
)
from src.evaluation import aggregate_metrics, query_metrics, relevant_ranks
from src.fusion import reciprocal_rank_fusion
from src.vector_store import (
    DEFAULT_COLLECTION,
    create_persistent_client,
    get_collection,
    search_collection,
)


def parse_args() -> argparse.Namespace:
    """Definisce dataset, corpus, indice e parametri di valutazione."""
    parser = argparse.ArgumentParser(
        description="Valuta vector, BM25 e RRF su domande con fonte attesa."
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=Path("artifacts/smoke/questions.json"),
    )
    parser.add_argument(
        "--chunks",
        type=Path,
        default=Path("artifacts/smoke/chunks.jsonl"),
    )
    parser.add_argument("--database", type=Path, default=Path("artifacts/smoke/chroma_db"))
    parser.add_argument("--collection", default="rag_smoke")
    parser.add_argument("--embedding-model", default=DEFAULT_MODEL)
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/smoke/retrieval_report.json"),
    )
    return parser.parse_args()


def percentile(values: list[float], fraction: float) -> float:
    """Calcola un percentile tramite interpolazione lineare."""
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def latency_summary(values: list[float]) -> dict[str, float]:
    """Riassume media, p50, p95 e throughput di una fase."""
    mean = statistics.mean(values) if values else 0.0
    return {
        "mean": mean,
        "p50": percentile(values, 0.50),
        "p95": percentile(values, 0.95),
        "queries_per_second": 1.0 / mean if mean else 0.0,
    }


def main() -> None:
    """Esegue tutte le query e salva un report JSON riproducibile."""
    args = parse_args()
    if args.candidate_k <= 0 or args.rrf_k < 0:
        raise SystemExit("candidate-k deve essere > 0 e rrf-k >= 0")
    questions = json.loads(args.questions.read_text(encoding="utf-8"))
    chunks = load_chunks_jsonl(args.chunks)
    chunk_summary = summarize_records(chunks, require_embeddings=False)
    validate_questions(args.questions, chunk_summary)
    bm25 = BM25Retriever(chunks)
    chunk_lookup = {str(chunk["chunk_id"]): chunk for chunk in chunks}
    encoder = load_sentence_transformer(args.embedding_model)
    client = create_persistent_client(args.database)
    collection = get_collection(
        client,
        args.collection,
        expected_count=chunk_summary.count,
        expected_model=args.embedding_model,
        expected_fingerprint=chunk_summary.corpus_fingerprint,
    )

    evaluations: dict[str, list[dict[str, float]]] = {
        "vector": [],
        "bm25": [],
        "hybrid_rrf": [],
        "adaptive": [],
    }
    latency: dict[str, list[float]] = {
        "embedding": [],
        "vector_search": [],
        "bm25": [],
        "rrf_fusion_only": [],
        "adaptive_fusion_only": [],
        "vector_total": [],
        "bm25_total": [],
        "hybrid_total": [],
        "adaptive_total": [],
    }
    details: list[dict[str, object]] = []

    for number, item in enumerate(questions, start=1):
        question = str(item["question"])
        started = time.perf_counter()
        query_vector = embed_query(question, encoder)
        embedding_seconds = time.perf_counter() - started
        latency["embedding"].append(embedding_seconds)

        started = time.perf_counter()
        vector_results = search_collection(
            collection,
            query_vector,
            top_k=args.candidate_k,
            max_per_source=3,
        )
        vector_seconds = time.perf_counter() - started
        latency["vector_search"].append(vector_seconds)

        started = time.perf_counter()
        bm25_results = bm25.search(
            question,
            top_k=args.candidate_k,
            max_per_source=3,
        )
        bm25_seconds = time.perf_counter() - started
        latency["bm25"].append(bm25_seconds)

        started = time.perf_counter()
        hybrid_results = reciprocal_rank_fusion(
            {"vector": vector_results, "bm25": bm25_results},
            rrf_k=args.rrf_k,
            top_k=args.candidate_k,
        )
        rrf_seconds = time.perf_counter() - started
        latency["rrf_fusion_only"].append(rrf_seconds)

        started = time.perf_counter()
        adaptive_results, diagnostics = adaptive_fuse(
            question,
            chunks,
            vector_results,
            bm25_results,
            chunk_lookup=chunk_lookup,
            candidate_k=args.candidate_k,
            final_k=args.candidate_k,
            rrf_k=args.rrf_k,
        )
        adaptive_fusion_seconds = time.perf_counter() - started
        latency["adaptive_fusion_only"].append(adaptive_fusion_seconds)

        # Questi valori comprendono tutte le componenti necessarie a produrre
        # una classifica. Sono le latenze confrontabili percepite dal chiamante;
        # i tempi sopra restano disponibili per la diagnosi delle singole fasi.
        latency["vector_total"].append(embedding_seconds + vector_seconds)
        latency["bm25_total"].append(bm25_seconds)
        latency["hybrid_total"].append(
            embedding_seconds + vector_seconds + bm25_seconds + rrf_seconds
        )
        latency["adaptive_total"].append(
            embedding_seconds
            + vector_seconds
            + bm25_seconds
            + adaptive_fusion_seconds
        )

        # La stessa domanda viene valutata con i quattro metodi, evitando dataset
        # o parametri differenti tra un confronto e l'altro.
        result_sets = {
            "vector": vector_results,
            "bm25": bm25_results,
            "hybrid_rrf": hybrid_results,
            "adaptive": adaptive_results,
        }
        cutoffs = tuple(sorted({1, 3, 5, args.candidate_k}))
        item_metrics = {
            retriever: query_metrics(results, item, cutoffs=cutoffs)
            for retriever, results in result_sets.items()
        }
        item_ranks = {
            retriever: relevant_ranks(results, item)
            for retriever, results in result_sets.items()
        }
        for retriever, metrics in item_metrics.items():
            evaluations[retriever].append(metrics)

        details.append(
            {
                **item,
                "ranks": item_ranks,
                "metrics": item_metrics,
                "detected_query_type": diagnostics["query_type"],
            }
        )
        print(f"[{number}/{len(questions)}] {item['question_id']}")

    categories = sorted({str(item.get("category", "uncategorized")) for item in details})
    metrics_by_category: dict[str, dict[str, dict[str, float]]] = {}
    for category in categories:
        category_items = [
            item for item in details if item.get("category", "uncategorized") == category
        ]
        metrics_by_category[category] = {
            retriever: aggregate_metrics(
                [item["metrics"][retriever] for item in category_items]
            )
            for retriever in evaluations
        }

    report = {
        "question_count": len(questions),
        "chunk_count": len(chunks),
        "candidate_k": args.candidate_k,
        "rrf_k": args.rrf_k,
        "metric_note": (
            "Hit@k misura la presenza di almeno una fonte rilevante; "
            "Recall@k la quota delle fonti rilevanti; Precision@k la quota "
            "dei risultati utili; MAP@candidate_k e nDCG valutano "
            "l'ordinamento. I cutoff rispettano le posizioni reali dei chunk: "
            "una fonte è contata rilevante una sola volta, ma i chunk duplicati "
            "continuano a occupare posizioni nella classifica."
        ),
        "metrics": {
            name: aggregate_metrics(values)
            for name, values in evaluations.items()
        },
        "metrics_by_category": metrics_by_category,
        "latency_seconds": {
            name: latency_summary(values) for name, values in latency.items()
        },
        "details": details,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\nRISULTATI")
    print("Retriever      H@1    R@5    P@5    MRR    MAP    nDCG@5")
    for name, metrics in report["metrics"].items():
        print(
            f"{name:<14} "
            f"{metrics['hit@1']:.3f}     "
            f"{metrics['recall@5']:.3f}  "
            f"{metrics['precision@5']:.3f}  "
            f"{metrics['mrr']:.3f}  "
            f"{metrics['map']:.3f}  "
            f"{metrics['ndcg@5']:.3f}"
        )
    for category, category_metrics in metrics_by_category.items():
        print(f"\nCATEGORIA: {category}")
        for name, metrics in category_metrics.items():
            print(
                f"{name:<14} "
                f"H@1={metrics['hit@1']:.3f} "
                f"R@5={metrics['recall@5']:.3f} "
                f"P@5={metrics['precision@5']:.3f} "
                f"MAP={metrics['map']:.3f} "
                f"nDCG@5={metrics['ndcg@5']:.3f}"
            )
    print("\nLATENZE (secondi)")
    for name, values in report["latency_seconds"].items():
        print(
            f"{name:<14} media={values['mean']:.4f} "
            f"p50={values['p50']:.4f} p95={values['p95']:.4f}"
        )
    print(f"\nReport: {args.output.resolve()}")


if __name__ == "__main__":
    main()
