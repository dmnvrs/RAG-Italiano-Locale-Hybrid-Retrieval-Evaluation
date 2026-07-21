"""Test della fase 1: Unicode, metadati, overlap e output JSONL."""

from __future__ import annotations

import json
import tempfile
import unicodedata
import unittest
from pathlib import Path

from src.chunk_documents import chunk_document
from src.load_documents import load_txt_documents
from src.models import Document
from src.pipeline import run_pipeline


class PhaseOneTests(unittest.TestCase):
    """Verifica che l'ingestione produca chunk riproducibili e validi."""
    def test_loader_normalizes_unicode_nfc(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            decomposed = "modalita\u0300 di rimborso"
            (data_dir / "prova.txt").write_text(decomposed, encoding="utf-8")

            document = load_txt_documents(data_dir)[0]

            self.assertTrue(unicodedata.is_normalized("NFC", document.text))
            self.assertEqual(document.source, "prova.txt")
            self.assertEqual(document.text, "modalità di rimborso")

    def test_chunking_creates_overlap_and_metadata(self) -> None:
        document = Document("doc_test", "test.txt", " ".join(["parola"] * 80))

        chunks = chunk_document(document, chunk_size=100, chunk_overlap=20)

        self.assertGreater(len(chunks), 1)
        self.assertEqual(chunks[0].chunk_id, "doc_test_chunk_0000")
        self.assertEqual(chunks[0].source, "test.txt")
        self.assertLess(chunks[1].start_char, chunks[0].end_char)
        self.assertLessEqual(chunks[0].end_char - chunks[0].start_char, 100)
        self.assertTrue(
            chunks[1].start_char == 0
            or document.text[chunks[1].start_char - 1].isspace()
        )

    def test_chunking_always_advances_with_maximum_valid_overlap(self) -> None:
        """Un overlap pari a chunk_size-1 non deve causare cicli infiniti."""
        document = Document("doc_progress", "progress.txt", "x" * 40)

        chunks = chunk_document(document, chunk_size=10, chunk_overlap=9)

        self.assertGreater(len(chunks), 1)
        starts = [chunk.start_char for chunk in chunks]
        self.assertEqual(starts, sorted(set(starts)))
        self.assertEqual(chunks[-1].end_char, len(document.text))

    def test_offsets_match_saved_text_after_whitespace_trim(self) -> None:
        document = Document(
            "doc_offsets",
            "offsets.txt",
            "  primo paragrafo.  secondo paragrafo.  ",
        )

        chunks = chunk_document(document, chunk_size=20, chunk_overlap=5)

        self.assertTrue(chunks)
        for chunk in chunks:
            self.assertEqual(
                document.text[chunk.start_char:chunk.end_char],
                chunk.text,
            )

    def test_pipeline_writes_valid_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            data_dir = root / "data"
            data_dir.mkdir()
            (data_dir / "documento.txt").write_text(
                "Un testo italiano sufficientemente lungo per il test.",
                encoding="utf-8",
            )
            output = root / "output" / "chunks.jsonl"

            documents, chunks = run_pipeline(data_dir, output, 30, 5)
            rows = [
                json.loads(line)
                for line in output.read_text(encoding="utf-8").splitlines()
            ]

            self.assertEqual(len(documents), 1)
            self.assertEqual(len(rows), len(chunks))
            self.assertEqual(rows[0]["source"], "documento.txt")
            self.assertIn("text", rows[0])

    def test_pipeline_rejects_an_empty_corpus(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            data_dir = root / "data"
            data_dir.mkdir()

            with self.assertRaisesRegex(ValueError, "Nessun documento"):
                run_pipeline(data_dir, root / "chunks.jsonl")


if __name__ == "__main__":
    unittest.main()
