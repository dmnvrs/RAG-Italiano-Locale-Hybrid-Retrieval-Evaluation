"""Test della baseline BM25 e della tokenizzazione italiana."""

from __future__ import annotations

import unittest

from src.bm25_retriever import BM25Retriever, tokenize


def chunk(chunk_id: str, source: str, text: str) -> dict[str, object]:
    """Costruisce un chunk lessicale minimale."""
    return {
        "chunk_id": chunk_id,
        "document_id": f"doc_{chunk_id}",
        "source": source,
        "chunk_index": 0,
        "start_char": 0,
        "end_char": len(text),
        "text": text,
    }


class PhaseFiveTests(unittest.TestCase):
    """Verifica ranking esatto, accenti, codici e query senza risultati."""
    def setUp(self) -> None:
        self.chunks = [
            chunk(
                "conto_0",
                "conti.txt",
                "Per aprire il conto servono documento di identità e codice fiscale.",
            ),
            chunk(
                "credito_0",
                "credito.txt",
                "Il finanziamento può essere rimborsato anticipatamente.",
            ),
        ]

    def test_tokenizer_handles_accents_and_legal_numbers(self) -> None:
        tokens = tokenize("Identità, D.Lgs. 231/2007 e modalità.")

        self.assertIn("identità", tokens)
        self.assertIn("231/2007", tokens)
        self.assertIn("modalità", tokens)

    def test_bm25_ranks_exact_terms_first(self) -> None:
        retriever = BM25Retriever(self.chunks)

        results = retriever.search("documento e codice fiscale", top_k=2)

        self.assertEqual(results[0]["chunk_id"], "conto_0")
        self.assertGreater(results[0]["bm25_score"], 0)

    def test_bm25_returns_empty_for_unknown_terms(self) -> None:
        retriever = BM25Retriever(self.chunks)

        results = retriever.search("meteorologia vulcanologia")

        self.assertEqual(results, [])

    def test_bm25_can_limit_chunks_per_source(self) -> None:
        chunks = [
            chunk("a1", "a.txt", "procedura documento"),
            chunk("a2", "a.txt", "procedura documento allegato"),
            chunk("b1", "b.txt", "procedura documento"),
        ]

        results = BM25Retriever(chunks).search(
            "procedura documento",
            top_k=2,
            max_per_source=1,
        )

        self.assertEqual({item["source"] for item in results}, {"a.txt", "b.txt"})


if __name__ == "__main__":
    unittest.main()
