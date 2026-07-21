"""Test del router e del Weighted RRF della fase 8."""

from __future__ import annotations

import unittest

from src.adaptive_retriever import adaptive_fuse
from src.fusion import reciprocal_rank_fusion
from src.query_router import classify_query, contains_identifier


class PhaseEightTests(unittest.TestCase):
    """Verifica codici strutturati e contributi pesati."""

    def test_router_detects_procedure_code(self) -> None:
        route = classify_query("Qual è la soglia di PR-001-2027?")

        self.assertEqual(route["query_type"], "exact")
        self.assertEqual(route["identifiers"], ["PR-001-2027"])

    def test_router_keeps_descriptive_question_semantic(self) -> None:
        route = classify_query("Come si gestisce una pratica incompleta?")

        self.assertEqual(route["query_type"], "semantic")
        self.assertEqual(route["identifiers"], [])

    def test_identifier_matching_is_case_insensitive(self) -> None:
        self.assertTrue(
            contains_identifier("Codice procedura: pr-001-2027", ["PR-001-2027"])
        )

    def test_weighted_rrf_favors_bm25(self) -> None:
        vector = [{"chunk_id": "wrong", "rank": 1, "text": "", "source": "w"}]
        bm25 = [{"chunk_id": "right", "rank": 1, "text": "", "source": "r"}]

        fused = reciprocal_rank_fusion(
            {"vector": vector, "bm25": bm25},
            weights={"vector": 0.5, "bm25": 3.0},
            top_k=2,
        )

        self.assertEqual(fused[0]["chunk_id"], "right")

    def test_multiple_identifiers_diversify_final_sources(self) -> None:
        chunks = [
            {
                "chunk_id": "a1",
                "source": "pr-001-2027.txt",
                "text": "PR-001-2027 primo",
            },
            {
                "chunk_id": "a2",
                "source": "pr-001-2027.txt",
                "text": "PR-001-2027 secondo",
            },
            {
                "chunk_id": "b1",
                "source": "pr-002-2027.txt",
                "text": "PR-002-2027",
            },
        ]
        ranking = [
            {**chunks[0], "rank": 1},
            {**chunks[1], "rank": 2},
            {**chunks[2], "rank": 3},
        ]

        results, _ = adaptive_fuse(
            "Confronta PR-001-2027 e PR-002-2027",
            chunks,
            ranking,
            ranking,
            candidate_k=3,
            final_k=2,
        )

        self.assertEqual(
            [result["source"] for result in results],
            ["pr-001-2027.txt", "pr-002-2027.txt"],
        )


if __name__ == "__main__":
    unittest.main()
