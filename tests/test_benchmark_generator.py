"""Test di isolamento e coerenza del generatore di benchmark."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from generate_stress_data import (
    build_document,
    build_multi_document_question,
    prepare_output_directory,
)


class BenchmarkGeneratorTests(unittest.TestCase):
    """Impedisce contaminazioni e scorciatoie nel dataset sintetico."""

    def test_five_hundred_semantic_queries_are_unique_without_edition(self) -> None:
        questions = [
            str(build_document(index, 1)[1]["questions"][1]["question"])
            for index in range(500)
        ]

        self.assertEqual(len(questions), len(set(questions)))
        self.assertTrue(all("versione numero" not in question for question in questions))

    def test_clean_removes_generated_files_recursively(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            nested = root / "old"
            nested.mkdir()
            generated = nested / "pr-001-2027.txt"
            generated.write_text("vecchio", encoding="utf-8")

            prepare_output_directory(root, clean=True)

            self.assertFalse(generated.exists())

    def test_foreign_txt_is_rejected_instead_of_being_indexed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "appunti.txt").write_text("estraneo", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "file TXT estranei"):
                prepare_output_directory(root, clean=True)

    def test_multi_document_question_names_every_relevant_source(self) -> None:
        sources = [f"pr-{index:03d}-2027.txt" for index in range(1, 8)]

        question = build_multi_document_question(1, "tema", sources)

        self.assertEqual(question["relevant_sources"], sources[:5])
        text = str(question["question"])
        for source in sources[:5]:
            self.assertIn(Path(source).stem.upper(), text)
        self.assertNotIn(Path(sources[5]).stem.upper(), text)


if __name__ == "__main__":
    unittest.main()
