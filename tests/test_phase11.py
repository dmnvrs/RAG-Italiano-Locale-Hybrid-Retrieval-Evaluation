"""Test delle metriche avanzate e delle annotazioni multi-documento."""

from __future__ import annotations

import unittest

from src.evaluation import aggregate_metrics, query_metrics
from generate_stress_data import (
    SCENARIOS,
    STRESS_PROFILES,
    TOPICS,
    build_document,
)


class PhaseElevenTests(unittest.TestCase):
    """Verifica Recall, Precision, F1, MAP e nDCG su più fonti."""

    def test_multi_document_metrics_are_distinct_from_hit(self) -> None:
        item = {"relevant_sources": ["a.txt", "b.txt", "c.txt"]}
        results = [
            {"source": "a.txt"},
            {"source": "irrilevante.txt"},
            {"source": "b.txt"},
        ]

        metrics = query_metrics(results, item, cutoffs=(1, 3))

        self.assertEqual(metrics["hit@3"], 1.0)
        self.assertAlmostEqual(metrics["precision@3"], 2 / 3)
        self.assertAlmostEqual(metrics["recall@3"], 2 / 3)
        self.assertAlmostEqual(metrics["f1@3"], 2 / 3)
        self.assertAlmostEqual(metrics["average_precision"], (1 + 2 / 3) / 3)
        self.assertGreater(metrics["ndcg@3"], 0.0)
        self.assertLess(metrics["ndcg@3"], 1.0)

    def test_aggregate_exposes_map(self) -> None:
        evaluations = [
            {"mrr": 1.0, "average_precision": 0.5},
            {"mrr": 0.5, "average_precision": 1.0},
        ]

        metrics = aggregate_metrics(evaluations)

        self.assertEqual(metrics["map"], 0.75)

    def test_stress_profiles_increase_monotonically(self) -> None:
        sizes = [
            STRESS_PROFILES[name]["documents"] * STRESS_PROFILES[name]["sections"]
            for name in ("smoke", "standard", "brutal")
        ]

        self.assertEqual(sizes, sorted(sizes))
        self.assertGreater(STRESS_PROFILES["brutal"]["documents"], 100)

    def test_semantic_questions_are_unique_across_editions(self) -> None:
        questions = []
        for index in range(500):
            _, metadata = build_document(index, sections=1)
            questions.append(metadata["questions"][1]["question"])

        self.assertEqual(len(questions), len(set(questions)))

    def test_semantic_question_uses_paraphrases_not_edition_number(self) -> None:
        _, metadata = build_document(0, sections=1)
        question = metadata["questions"][1]["question"].casefold()

        self.assertNotIn(TOPICS[0][0], question)
        self.assertNotIn("edizione 1", question)
        self.assertNotIn("numero uno", question)
        self.assertIn(SCENARIOS[0][1], question)

if __name__ == "__main__":
    unittest.main()
