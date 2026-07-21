"""Test della configurazione e delle funzioni dell'auto-tuner."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from generate_eval_set import select_chunks
from src.retrieval_config import RetrievalConfig
from src.tuned_retriever import tuned_search
from tune_retrieval import (
    assert_disjoint_sources,
    connected_split_flags,
    is_validation,
)


class PhaseNineTests(unittest.TestCase):
    """Verifica persistenza, campionamento e split deterministico."""

    def test_config_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "config.json"
            expected = RetrievalConfig(vector_weight=2.0, bm25_weight=0.5)
            expected.save(path)
            self.assertEqual(RetrievalConfig.load(path), expected)

    def test_chunk_sampling_covers_source_extremes(self) -> None:
        chunks = [
            {"source": "a.txt", "chunk_index": index, "chunk_id": f"a{index}"}
            for index in range(5)
        ]
        selected = select_chunks(chunks, 2)
        self.assertEqual([item["chunk_id"] for item in selected], ["a0", "a4"])

    def test_validation_split_is_deterministic(self) -> None:
        self.assertEqual(is_validation("q_001", 30), is_validation("q_001", 30))

    def test_connected_sources_always_share_the_same_partition(self) -> None:
        questions = [
            {"question_id": "a", "expected_source": "a.txt"},
            {"question_id": "b", "expected_source": "b.txt"},
            {
                "question_id": "multi",
                "relevant_sources": ["a.txt", "b.txt"],
            },
        ]

        flags = connected_split_flags(questions, [], validation_percent=30)

        self.assertEqual(flags[0], flags[1])
        self.assertEqual(flags[1], flags[2])

    def test_source_overlap_is_rejected(self) -> None:
        train = [{"question_id": "train", "expected_source": "same.txt"}]
        validation = [
            {"question_id": "validation", "relevant_sources": ["same.txt"]}
        ]

        with self.assertRaisesRegex(ValueError, "Leakage"):
            assert_disjoint_sources(train, validation, [])

    def test_invalid_retrieval_config_is_rejected(self) -> None:
        invalid_values = (
            {"vector_weight": 0.0, "bm25_weight": 0.0},
            {"vector_weight": -1.0},
            {"candidate_k": 0},
            {"candidate_k": 3, "final_k": 4},
            {"rrf_k": -1},
        )
        for values in invalid_values:
            with self.subTest(values=values), self.assertRaises(ValueError):
                RetrievalConfig(**values)

    def test_tuned_search_reuses_injected_bm25_and_skips_disabled_vector(self) -> None:
        class CachedBM25:
            calls = 0

            def search(
                self,
                question: str,
                *,
                top_k: int,
                max_per_source: int | None = None,
            ) -> list[dict[str, object]]:
                self.calls += 1
                return [{"chunk_id": "a", "source": "a.txt", "text": question, "rank": 1}]

        bm25 = CachedBM25()
        config = RetrievalConfig(vector_weight=0.0, bm25_weight=1.0)

        first = tuned_search("prima", None, object(), [], config, bm25_retriever=bm25)  # type: ignore[arg-type]
        second = tuned_search("seconda", None, object(), [], config, bm25_retriever=bm25)  # type: ignore[arg-type]

        self.assertEqual(bm25.calls, 2)
        self.assertEqual(first[0]["chunk_id"], "a")
        self.assertEqual(second[0]["chunk_id"], "a")


if __name__ == "__main__":
    unittest.main()
