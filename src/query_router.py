"""Classificazione leggera delle query per scegliere la strategia di retrieval.

Il router non usa un LLM: cerca identificativi strutturati tipici di procedure,
norme o prodotti. Una query con un codice esatto richiede un comportamento
diverso da una domanda puramente descrittiva.
"""

from __future__ import annotations

import re


# Esempi riconosciuti: PR-001-2027, AML-42, 231/2007, PSD2-RTS.
IDENTIFIER_PATTERN = re.compile(
    r"\b(?:[A-Z]{2,12}(?:[-/.][A-Z0-9]{1,16})+|\d{2,4}/\d{2,4})\b",
    re.IGNORECASE,
)


def extract_identifiers(question: str) -> list[str]:
    """Estrae codici univoci preservando l'ordine e rimuovendo duplicati."""
    identifiers: list[str] = []
    seen: set[str] = set()
    for match in IDENTIFIER_PATTERN.findall(question):
        normalized = match.casefold()
        if normalized not in seen:
            identifiers.append(match)
            seen.add(normalized)
    return identifiers


def classify_query(question: str) -> dict[str, object]:
    """Restituisce tipo di query e identificativi trovati."""
    identifiers = extract_identifiers(question)
    return {
        "query_type": "exact" if identifiers else "semantic",
        "identifiers": identifiers,
    }


def contains_identifier(text: str, identifiers: list[str]) -> bool:
    """Controlla se il testo contiene almeno uno degli identificativi."""
    normalized_text = text.casefold()
    return any(identifier.casefold() in normalized_text for identifier in identifiers)

