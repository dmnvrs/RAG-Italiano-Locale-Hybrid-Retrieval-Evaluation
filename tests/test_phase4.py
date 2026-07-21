"""Test della fase 4 senza avviare realmente Ollama."""

from __future__ import annotations

import unittest

from src.context_builder import build_context, build_messages
from src.generator import generate_answer


class FakeMessage:
    content = "Il cliente presenta un documento. [conti.txt, chunk_1]"


class FakeResponse:
    message = FakeMessage()


class FakeOllamaClient:
    """Registra la richiesta e restituisce una risposta deterministica."""
    def chat(self, **kwargs: object) -> FakeResponse:
        self.payload = kwargs
        return FakeResponse()


class PhaseFourTests(unittest.TestCase):
    """Verifica fonti nel contesto e parametri della generazione."""
    def test_context_contains_traceable_sources(self) -> None:
        results = [
            {
                "source": "conti.txt",
                "chunk_id": "chunk_1",
                "text": "Serve un documento di identità.",
            }
        ]

        context = build_context(results)
        messages = build_messages("Cosa serve?", context)

        self.assertIn("[FONTE 1]", context)
        self.assertIn("conti.txt", context)
        self.assertIn("Riferimento: [conti.txt, chunk_1]", context)
        self.assertIn("chunk_1", messages[1]["content"])
        self.assertIn("esclusivamente", messages[0]["content"])

    def test_generator_uses_low_temperature(self) -> None:
        client = FakeOllamaClient()

        answer = generate_answer(
            client,
            [{"role": "user", "content": "Domanda"}],
            model="test-model",
        )

        self.assertIn("conti.txt", answer)
        self.assertEqual(client.payload["model"], "test-model")
        self.assertEqual(client.payload["options"]["temperature"], 0.1)
        self.assertFalse(client.payload["stream"])


if __name__ == "__main__":
    unittest.main()
