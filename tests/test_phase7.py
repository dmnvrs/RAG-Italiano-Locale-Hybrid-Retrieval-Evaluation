"""Test delle metriche usate nello stress test."""

from __future__ import annotations

import unittest

from src.evaluation import aggregate_metrics, first_relevant_rank, query_metrics, rank_metrics


class PhaseSevenTests(unittest.TestCase):
    """Verifica rango rilevante, recall e MRR in presenza di insuccessi."""
    def test_first_relevant_rank_uses_expected_source(self) -> None:
        results = [
            {"source": "a.txt"},
            {"source": "b.txt"},
            {"source": "b.txt"},
        ]

        self.assertEqual(first_relevant_rank(results, "b.txt"), 2)
        self.assertIsNone(first_relevant_rank(results, "c.txt"))

    def test_metrics_include_misses(self) -> None:
        metrics = rank_metrics([1, 2, 5, None])

        self.assertEqual(metrics["hit@1"], 0.25)
        self.assertEqual(metrics["hit@3"], 0.5)
        self.assertEqual(metrics["hit@5"], 0.75)
        self.assertAlmostEqual(metrics["mrr"], (1 + 1 / 2 + 1 / 5) / 4)

    def test_true_recall_supports_multiple_relevant_sources(self) -> None:
        item = {"relevant_sources": ["a.txt", "b.txt"]}
        results = [
            {"source": "a.txt", "chunk_id": "a1"},
            {"source": "x.txt", "chunk_id": "x1"},
            {"source": "a.txt", "chunk_id": "a2"},
            {"source": "b.txt", "chunk_id": "b1"},
        ]
        metrics = query_metrics(results, item)
        self.assertEqual(metrics["hit@1"], 1.0)
        self.assertEqual(metrics["recall@1"], 0.5)
        # Il secondo chunk di a.txt occupa davvero il terzo posto del contesto;
        # b.txt è quarto e non deve essere promosso artificialmente.
        self.assertEqual(metrics["recall@3"], 0.5)
        self.assertEqual(metrics["recall@5"], 1.0)
        self.assertGreater(metrics["ndcg@5"], metrics["ndcg@3"])

    def test_source_deduplication_does_not_renumber_raw_ranks(self) -> None:
        item = {"relevant_sources": ["target.txt"]}
        results = [
            {"source": "noise.txt", "chunk_id": "n1"},
            {"source": "noise.txt", "chunk_id": "n2"},
            {"source": "noise.txt", "chunk_id": "n3"},
            {"source": "target.txt", "chunk_id": "t1"},
        ]

        metrics = query_metrics(results, item, cutoffs=(3, 5))

        self.assertEqual(metrics["hit@3"], 0.0)
        self.assertEqual(metrics["hit@5"], 1.0)
        self.assertEqual(metrics["mrr"], 0.25)

    def test_aggregate_metrics_uses_macro_average(self) -> None:
        values = [
            {"hit@1": 1.0, "recall@1": 0.5, "mrr": 1.0},
            {"hit@1": 0.0, "recall@1": 0.0, "mrr": 0.0},
        ]
        self.assertEqual(
            aggregate_metrics(values),
            {"hit@1": 0.5, "recall@1": 0.25, "mrr": 0.5},
        )


if __name__ == "__main__":
    unittest.main()
