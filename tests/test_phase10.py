"""Test del reranker con uno scorer fittizio e deterministico."""

from __future__ import annotations

import unittest

from src.reranker import rerank_results


class FakeScorer:
    """Assegna score in base alla presenza della parola 'corretto'."""

    def predict(
        self,
        sentences: list[tuple[str, str]],
        *,
        batch_size: int,
        show_progress_bar: bool,
    ) -> list[float]:
        self.pairs = sentences
        self.batch_size = batch_size
        return [1.0 if "corretto" in passage else 0.1 for _, passage in sentences]


class PhaseTenTests(unittest.TestCase):
    """Verifica riordinamento, rango originale e limite top-k."""

    def test_reranker_promotes_more_relevant_candidate(self) -> None:
        candidates = [
            {"chunk_id": "a", "source": "a.txt", "text": "testo generico", "rank": 1},
            {"chunk_id": "b", "source": "b.txt", "text": "testo corretto", "rank": 2},
        ]

        results = rerank_results("domanda", candidates, FakeScorer(), top_k=1)

        self.assertEqual(results[0]["chunk_id"], "b")
        self.assertEqual(results[0]["rank"], 1)
        self.assertEqual(results[0]["retrieval_rank"], 2)
        self.assertEqual(results[0]["rerank_score"], 1.0)

    def test_empty_candidates_return_empty_list(self) -> None:
        self.assertEqual(rerank_results("domanda", [], FakeScorer()), [])


if __name__ == "__main__":
    unittest.main()

