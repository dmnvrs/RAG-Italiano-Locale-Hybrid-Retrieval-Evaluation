"""Test della fase 3 con una collection Chroma simulata in memoria."""

from __future__ import annotations

import unittest

from src.vector_store import index_records, search_collection


class FakeCollection:
    """Espone soltanto i metodi Chroma usati dal progetto."""
    def __init__(self) -> None:
        self.upsert_payload: dict[str, object] = {}
        self.upsert_calls: list[dict[str, object]] = []

    def upsert(self, **kwargs: object) -> None:
        self.upsert_payload = kwargs
        self.upsert_calls.append(kwargs)

    def count(self) -> int:
        return 2

    def query(self, **kwargs: object) -> dict[str, object]:
        self.query_payload = kwargs
        return {
            "ids": [["chunk_b", "chunk_a"]],
            "documents": [["testo B", "testo A"]],
            "metadatas": [
                [
                    {"source": "b.txt", "chunk_index": 0},
                    {"source": "a.txt", "chunk_index": 0},
                ]
            ],
            "distances": [[0.1, 0.3]],
        }


def make_record(chunk_id: str) -> dict[str, object]:
    """Crea un record minimo ma completo per i test di indicizzazione."""
    return {
        "chunk_id": chunk_id,
        "document_id": "doc_1",
        "source": "test.txt",
        "chunk_index": 0,
        "start_char": 0,
        "end_char": 5,
        "text": "testo",
        "embedding_model": "test-model",
        "embedding_dimension": 2,
        "embedding": [0.6, 0.8],
    }


class PhaseThreeTests(unittest.TestCase):
    """Verifica upsert, batch e trasformazione distanza/similarità."""
    def test_index_preserves_ids_vectors_and_metadata(self) -> None:
        collection = FakeCollection()

        indexed = index_records(collection, [make_record("chunk_1")])

        self.assertEqual(indexed, 1)
        self.assertEqual(collection.upsert_payload["ids"], ["chunk_1"])
        self.assertEqual(collection.upsert_payload["embeddings"], [[0.6, 0.8]])
        metadata = collection.upsert_payload["metadatas"][0]
        self.assertEqual(metadata["source"], "test.txt")

    def test_search_orders_results_and_converts_cosine_distance(self) -> None:
        collection = FakeCollection()

        results = search_collection(collection, [0.6, 0.8], top_k=5)

        self.assertEqual(results[0]["chunk_id"], "chunk_b")
        self.assertAlmostEqual(results[0]["similarity"], 0.9)
        self.assertEqual(results[1]["rank"], 2)
        self.assertEqual(collection.query_payload["n_results"], 2)

    def test_index_splits_large_input_into_batches(self) -> None:
        collection = FakeCollection()
        records = [make_record(f"chunk_{index}") for index in range(5)]

        indexed = index_records(collection, records, batch_size=2)

        self.assertEqual(indexed, 5)
        self.assertEqual(len(collection.upsert_calls), 3)
        self.assertEqual(
            [len(call["ids"]) for call in collection.upsert_calls],
            [2, 2, 1],
        )

    def test_vector_search_can_diversify_sources(self) -> None:
        class RepeatedSources(FakeCollection):
            def count(self) -> int:
                return 6

            def query(self, **kwargs: object) -> dict[str, object]:
                self.query_payload = kwargs
                return {
                    "ids": [[f"chunk_{index}" for index in range(6)]],
                    "documents": [[f"testo {index}" for index in range(6)]],
                    "metadatas": [[
                        {"source": source, "chunk_index": index}
                        for index, source in enumerate(
                            ("a.txt", "a.txt", "b.txt", "b.txt", "c.txt", "d.txt")
                        )
                    ]],
                    "distances": [[0.1 + index * 0.01 for index in range(6)]],
                }

        collection = RepeatedSources()
        results = search_collection(
            collection,
            [0.6, 0.8],
            top_k=3,
            max_per_source=1,
        )

        self.assertEqual([item["source"] for item in results], ["a.txt", "b.txt", "c.txt"])
        self.assertEqual([item["rank"] for item in results], [1, 2, 3])

    def test_vector_search_expands_until_diversified_top_k_is_full(self) -> None:
        class ProgressiveCollection(FakeCollection):
            def __init__(self) -> None:
                super().__init__()
                self.requested: list[int] = []

            def count(self) -> int:
                return 12

            def query(self, **kwargs: object) -> dict[str, object]:
                limit = int(kwargs["n_results"])
                self.requested.append(limit)
                sources = ["a.txt"] * 10 + ["b.txt", "c.txt"]
                count = min(limit, len(sources))
                return {
                    "ids": [[f"chunk_{index}" for index in range(count)]],
                    "documents": [[f"testo {index}" for index in range(count)]],
                    "metadatas": [[
                        {"source": sources[index], "chunk_index": index}
                        for index in range(count)
                    ]],
                    "distances": [[0.1 + index * 0.01 for index in range(count)]],
                }

        collection = ProgressiveCollection()
        results = search_collection(
            collection,
            [0.6, 0.8],
            top_k=3,
            max_per_source=1,
            oversample_factor=2,
        )

        self.assertEqual(collection.requested, [6, 12])
        self.assertEqual([item["source"] for item in results], ["a.txt", "b.txt", "c.txt"])


if __name__ == "__main__":
    unittest.main()
