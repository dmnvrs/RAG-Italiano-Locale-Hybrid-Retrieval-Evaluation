"""Test della Reciprocal Rank Fusion indipendenti dai retriever reali."""

from __future__ import annotations

import unittest

from src.fusion import reciprocal_rank_fusion


def result(chunk_id: str, rank: int, source: str = "test.txt") -> dict[str, object]:
    """Crea un risultato classificato minimale."""
    return {
        "chunk_id": chunk_id,
        "rank": rank,
        "source": source,
        "text": f"Testo {chunk_id}",
    }


class PhaseSixTests(unittest.TestCase):
    """Verifica formula RRF, scale native e gestione dei duplicati."""
    def test_rrf_rewards_chunks_present_in_both_rankings(self) -> None:
        vector = [result("a", 1), result("b", 2), result("c", 3)]
        bm25 = [result("c", 1), result("a", 2), result("d", 3)]

        fused = reciprocal_rank_fusion(
            {"vector": vector, "bm25": bm25},
            rrf_k=60,
            top_k=4,
        )

        self.assertEqual([item["chunk_id"] for item in fused[:2]], ["a", "c"])
        self.assertEqual(
            fused[0]["retriever_ranks"],
            {"vector": 1, "bm25": 2},
        )
        self.assertAlmostEqual(
            fused[0]["rrf_score"],
            1 / 61 + 1 / 62,
        )

    def test_rrf_does_not_compare_native_scores(self) -> None:
        vector = [{**result("a", 1), "similarity": 0.01}]
        bm25 = [{**result("b", 1), "bm25_score": 1_000_000.0}]

        fused = reciprocal_rank_fusion(
            {"vector": vector, "bm25": bm25},
            rrf_k=60,
            top_k=2,
        )

        self.assertEqual(fused[0]["rrf_score"], fused[1]["rrf_score"])

    def test_duplicate_chunk_in_one_ranking_counts_once(self) -> None:
        fused = reciprocal_rank_fusion(
            {"vector": [result("a", 1), result("a", 2)]},
            rrf_k=60,
            top_k=2,
        )

        self.assertEqual(len(fused), 1)
        self.assertAlmostEqual(fused[0]["rrf_score"], 1 / 61)

    def test_zero_weight_retriever_contributes_no_candidates(self) -> None:
        fused = reciprocal_rank_fusion(
            {
                "vector": [result("vector_only", 1)],
                "bm25": [result("lexical", 1)],
            },
            weights={"vector": 0.0, "bm25": 1.0},
            top_k=5,
        )

        self.assertEqual([item["chunk_id"] for item in fused], ["lexical"])


if __name__ == "__main__":
    unittest.main()
