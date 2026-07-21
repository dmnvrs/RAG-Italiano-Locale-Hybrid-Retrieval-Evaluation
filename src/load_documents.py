"""Caricamento sicuro e deterministico dei documenti TXT UTF-8."""

from __future__ import annotations

import hashlib
import unicodedata
from pathlib import Path

from .models import Document


def normalize_text(text: str) -> str:
    """Normalizza Unicode e uniforma le terminazioni di riga."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return unicodedata.normalize("NFC", text)


def make_document_id(source: str) -> str:
    """Crea un ID stabile a partire dal percorso relativo della fonte."""
    # L'hash dipende dal percorso relativo, quindi resta stabile tra esecuzioni
    # ma cambia se due file omonimi si trovano in sottocartelle diverse.
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()[:12]
    return f"doc_{digest}"


def load_txt_documents(input_dir: Path) -> list[Document]:
    """Legge ricorsivamente i TXT, ignora i vuoti e conserva la fonte."""
    if not input_dir.exists():
        raise FileNotFoundError(f"La cartella di input non esiste: {input_dir}")
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Il percorso non è una cartella: {input_dir}")

    documents: list[Document] = []
    # L'ordinamento garantisce output identico a parità di corpus.
    for path in sorted(input_dir.rglob("*.txt")):
        source = path.relative_to(input_dir).as_posix()
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Il file non è UTF-8 valido: {source}") from exc

        normalized = normalize_text(text).strip()
        if not normalized:
            print(f"Avviso: file vuoto ignorato: {source}")
            continue

        documents.append(
            Document(
                document_id=make_document_id(source),
                source=source,
                text=normalized,
            )
        )

    return documents
