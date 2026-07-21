"""Test dei controlli che impediscono benchmark su artefatti mescolati."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.artifact_integrity import scan_jsonl, validate_questions
from src.vector_store import get_collection


class StoredCollection:
    def __init__(self, count: int, metadata: dict[str, object]) -> None:
        self._count = count
        self.metadata = metadata

    def count(self) -> int:
        return self._count


class ExistingClient:
    def __init__(self, collection: StoredCollection) -> None:
        self.collection = collection

    def get_collection(self, **_: object) -> StoredCollection:
        return self.collection


class MissingClient:
    def get_collection(self, **_: object) -> object:
        raise KeyError("missing")

    def get_or_create_collection(self, **_: object) -> object:  # pragma: no cover
        raise AssertionError("get_collection non deve creare collection")


class BrokenClient:
    def get_collection(self, **_: object) -> object:
        raise PermissionError("database non leggibile")


def write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )


def chunk_record(chunk_id: str = "chunk_1") -> dict[str, object]:
    return {
        "chunk_id": chunk_id,
        "document_id": "doc_1",
        "source": "a.txt",
        "chunk_index": 0,
        "start_char": 0,
        "end_char": 5,
        "text": "testo",
    }


class ArtifactIntegrityTests(unittest.TestCase):
    def test_missing_collection_fails_instead_of_creating_empty_index(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "non trovata"):
            get_collection(MissingClient(), "typo")

    def test_collection_metadata_mismatch_is_rejected(self) -> None:
        collection = StoredCollection(
            2,
            {
                "embedding_model": "wrong",
                "embedding_dimension": 768,
                "corpus_fingerprint": "abc",
            },
        )
        with self.assertRaisesRegex(RuntimeError, "embedding_model"):
            get_collection(
                ExistingClient(collection),
                expected_count=2,
                expected_model="expected",
            )

    def test_non_not_found_errors_keep_their_real_diagnostic(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "PermissionError.*non leggibile"):
            get_collection(BrokenClient(), "corrotta")

    def test_chunk_and_embedding_fingerprints_match(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            chunks_path = root / "chunks.jsonl"
            embeddings_path = root / "embeddings.jsonl"
            chunk = chunk_record()
            embedding = {
                **chunk,
                "embedding_model": "model",
                "embedding_dimension": 2,
                "embedding": [0.6, 0.8],
            }
            write_jsonl(chunks_path, [chunk])
            write_jsonl(embeddings_path, [embedding])

            chunks = scan_jsonl(chunks_path, require_embeddings=False)
            embeddings = scan_jsonl(embeddings_path, require_embeddings=True)

            self.assertEqual(chunks.corpus_fingerprint, embeddings.corpus_fingerprint)
            self.assertEqual(embeddings.embedding_model, "model")

    def test_question_source_missing_from_corpus_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            chunks_path = root / "chunks.jsonl"
            questions_path = root / "questions.json"
            write_jsonl(chunks_path, [chunk_record()])
            questions_path.write_text(
                json.dumps(
                    [{
                        "question_id": "q1",
                        "question": "Domanda?",
                        "expected_source": "missing.txt",
                    }]
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "fonti assenti"):
                validate_questions(
                    questions_path,
                    scan_jsonl(chunks_path, require_embeddings=False),
                )


if __name__ == "__main__":
    unittest.main()
