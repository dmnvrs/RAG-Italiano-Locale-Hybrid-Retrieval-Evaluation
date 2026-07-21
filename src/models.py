"""Modelli dati immutabili condivisi dalla pipeline documentale.

Le dataclass rendono espliciti i campi che devono sopravvivere dal documento
originale fino alle citazioni finali.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Document:
    """Documento normalizzato prima della suddivisione in chunk."""
    document_id: str
    source: str
    text: str


@dataclass(frozen=True)
class Chunk:
    """Porzione di documento con metadati e offset nel testo normalizzato."""
    chunk_id: str
    document_id: str
    source: str
    chunk_index: int
    start_char: int
    end_char: int
    text: str
    # Estratto iniziale del documento usato soltanto per contestualizzare
    # l'embedding; il testo mostrato e citato resta ``text``.
    document_context: str = ""

    def to_dict(self) -> dict[str, object]:
        """Converte la dataclass in un dizionario serializzabile in JSON."""
        return asdict(self)
