"""Client Ollama e generazione della risposta finale."""

from __future__ import annotations

from typing import Any


DEFAULT_OLLAMA_MODEL = "gemma3:4b"
DEFAULT_OLLAMA_HOST = "http://localhost:11434"


def create_ollama_client(host: str = DEFAULT_OLLAMA_HOST) -> Any:
    """Crea il client verso il server Ollama locale o configurato."""
    try:
        from ollama import Client
    except ImportError as exc:
        raise RuntimeError(
            "Manca il client Python di Ollama. Installare le dipendenze con: "
            "python -m pip install -r requirements.txt -c constraints-tested.txt"
        ) from exc
    return Client(host=host)


def generate_answer(
    client: Any,
    messages: list[dict[str, str]],
    *,
    model: str = DEFAULT_OLLAMA_MODEL,
) -> str:
    """Invia i messaggi a Ollama con temperatura bassa e valida la risposta."""
    try:
        # stream=False semplifica il prototipo; temperature 0.1 riduce la
        # variabilità e favorisce risposte aderenti al contesto.
        response = client.chat(
            model=model,
            messages=messages,
            stream=False,
            options={"temperature": 0.1},
        )
    except Exception as exc:
        raise RuntimeError(
            "Ollama non è raggiungibile oppure il modello non è disponibile. "
            "Verificare che Ollama sia avviato ed eseguire: "
            f"ollama pull {model}"
        ) from exc

    message = getattr(response, "message", None)
    content = getattr(message, "content", None)
    if content is None and isinstance(response, dict):
        content = response.get("message", {}).get("content")
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("Ollama ha restituito una risposta vuota")
    return content.strip()
