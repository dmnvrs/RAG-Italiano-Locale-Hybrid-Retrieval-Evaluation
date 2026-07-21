"""Suddivisione dei documenti in finestre sovrapposte basate sui caratteri."""

from __future__ import annotations

from .models import Chunk, Document


def _choose_end(text: str, start: int, target_end: int) -> int:
    """Preferisce un confine naturale senza superare target_end."""
    if target_end >= len(text):
        return len(text)

    # Cerchiamo un confine naturale soltanto nella seconda metà del chunk:
    # così non creiamo frammenti eccessivamente corti.
    search_start = start + (target_end - start) // 2
    for separator in ("\n\n", "\n", ". ", " "):
        position = text.rfind(separator, search_start, target_end)
        if position != -1:
            return position + len(separator)
    return target_end


def chunk_document(
    document: Document,
    chunk_size: int = 700,
    chunk_overlap: int = 100,
    document_context_chars: int = 1_200,
) -> list[Chunk]:
    """Crea chunk di un documento preservando offset, fonte e overlap."""
    if chunk_size <= 0:
        raise ValueError("chunk_size deve essere maggiore di zero")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap non può essere negativo")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap deve essere minore di chunk_size")
    if document_context_chars < 0:
        raise ValueError("document_context_chars non può essere negativo")

    chunks: list[Chunk] = []
    document_context = document.text[:document_context_chars].strip()
    start = 0
    index = 0

    while start < len(document.text):
        end = _choose_end(document.text, start, start + chunk_size)
        raw_chunk = document.text[start:end]
        # Gli offset devono identificare esattamente il testo salvato. Se si
        # eliminano spazi ai bordi, si correggono anche gli indici assoluti.
        leading_space = len(raw_chunk) - len(raw_chunk.lstrip())
        trailing_space = len(raw_chunk) - len(raw_chunk.rstrip())
        content_start = start + leading_space
        content_end = end - trailing_space
        chunk_text = document.text[content_start:content_end]

        if chunk_text:
            chunks.append(
                Chunk(
                    chunk_id=f"{document.document_id}_chunk_{index:04d}",
                    document_id=document.document_id,
                    source=document.source,
                    chunk_index=index,
                    start_char=content_start,
                    end_char=content_end,
                    text=chunk_text,
                    document_context=document_context,
                )
            )
            index += 1

        if end >= len(document.text):
            break

        # Torniamo indietro per creare l'overlap e poi ci riallineiamo a un
        # confine di parola, evitando inizi come "anziamento".
        next_start = max(0, end - chunk_overlap)
        if next_start > 0 and not document.text[next_start - 1].isspace():
            next_space = document.text.find(" ", next_start, end)
            next_newline = document.text.find("\n", next_start, end)
            boundaries = [
                position
                for position in (next_space, next_newline)
                if position != -1
            ]
            if boundaries:
                next_start = min(boundaries)
        while next_start < end and document.text[next_start].isspace():
            next_start += 1
        # Con overlap molto ampi e separatori particolari il riallineamento
        # potrebbe teoricamente riportare l'indice allo stesso punto. Questo
        # controllo rende impossibile un ciclo infinito e garantisce sempre un
        # avanzamento di almeno un carattere.
        if next_start <= start:
            next_start = start + 1
        start = next_start

    return chunks


def chunk_documents(
    documents: list[Document],
    chunk_size: int = 700,
    chunk_overlap: int = 100,
    document_context_chars: int = 1_200,
) -> list[Chunk]:
    """Applica il chunking a una lista di documenti mantenendone l'ordine."""
    return [
        chunk
        for document in documents
        for chunk in chunk_document(
            document,
            chunk_size,
            chunk_overlap,
            document_context_chars,
        )
    ]
