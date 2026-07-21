"""Test della fase 2 con un encoder fittizio, senza scaricare modelli."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

from src.embeddings import (
    embed_chunks,
    embed_jsonl_file,
    embed_query,
    load_chunks_jsonl,
    save_embeddings_jsonl,
)


class FakeEncoder:
    """Simula SentenceTransformer e registra i testi ricevuti."""
    def __init__(self) -> None:
        self.received: list[str] = []

    def encode(
        self,
        sentences: list[str],
        *,
        batch_size: int,
        normalize_embeddings: bool,
        show_progress_bar: bool,
    ) -> list[list[float]]:
        self.received.extend(sentences)
        return [[0.6, 0.8] for _ in sentences]


class PhaseTwoTests(unittest.TestCase):
    """Verifica prefissi E5, normalizzazione e persistenza degli embedding."""
    def test_document_and_query_use_e5_prefixes(self) -> None:
        encoder = FakeEncoder()
        chunks = [{"chunk_id": "chunk_1", "text": "Testo italiano"}]

        records = embed_chunks(chunks, encoder, model_name="test-model")
        query_vector = embed_query("Qual è la procedura?", encoder)

        self.assertEqual(encoder.received[0], "passage: Testo italiano")
        self.assertEqual(
            encoder.received[1],
            "query: Qual è la procedura?",
        )
        self.assertEqual(records[0]["embedding_dimension"], 2)
        self.assertEqual(records[0]["embedding_model"], "test-model")
        self.assertAlmostEqual(
            math.sqrt(sum(value**2 for value in query_vector)),
            1.0,
        )

    def test_document_context_is_added_only_to_embedding_input(self) -> None:
        encoder = FakeEncoder()
        chunk = {
            "chunk_id": "chunk_1",
            "text": "Passaggio profondo",
            "document_context": "Titolo e caso del documento",
        }

        record = embed_chunks([chunk], encoder)[0]

        self.assertIn("PASSAGGIO:\nPassaggio profondo", encoder.received[0])
        self.assertIn("CONTESTO DEL DOCUMENTO", encoder.received[0])
        self.assertEqual(record["text"], "Passaggio profondo")

    def test_load_embed_and_save_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            input_path = root / "chunks.jsonl"
            output_path = root / "embeddings.jsonl"
            input_path.write_text(
                json.dumps(
                    {
                        "chunk_id": "chunk_1",
                        "source": "test.txt",
                        "text": "Contenuto",
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            chunks = load_chunks_jsonl(input_path)
            records = embed_chunks(chunks, FakeEncoder())
            save_embeddings_jsonl(records, output_path)
            saved = json.loads(output_path.read_text(encoding="utf-8"))

            self.assertEqual(saved["chunk_id"], "chunk_1")
            self.assertEqual(saved["embedding"], [0.6, 0.8])

    def test_streaming_embedding_writes_all_batches_atomically(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            input_path = root / "chunks.jsonl"
            output_path = root / "embeddings.jsonl"
            rows = [
                {"chunk_id": f"chunk_{index}", "text": f"Testo {index}"}
                for index in range(5)
            ]
            input_path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )

            count, dimension = embed_jsonl_file(
                input_path,
                output_path,
                FakeEncoder(),
                model_name="test-model",
                batch_size=2,
            )

            saved = load_chunks_jsonl(output_path)
            self.assertEqual(count, 5)
            self.assertEqual(dimension, 2)
            self.assertEqual(len(saved), 5)
            self.assertFalse(output_path.with_suffix(".jsonl.partial").exists())


if __name__ == "__main__":
    unittest.main()
