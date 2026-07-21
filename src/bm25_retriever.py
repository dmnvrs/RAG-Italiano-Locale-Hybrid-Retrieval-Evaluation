"""Implementazione didattica di BM25 per la ricerca lessicale italiana.

La formula è esplicita per rendere osservabili tokenizzazione, IDF,
normalizzazione della lunghezza e saturazione della frequenza dei termini.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict


# Mantiene parole Unicode, numeri e riferimenti composti come 231/2007.
TOKEN_PATTERN = re.compile(r"[^\W_]+(?:[./-][^\W_]+)*", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Tokenizzazione lessicale leggera, senza stemming o stop-word removal."""
    return [token.casefold() for token in TOKEN_PATTERN.findall(text)]


class BM25Retriever:
    """Indice BM25 in memoria costruito sugli stessi chunk di ChromaDB."""
    def __init__(
        self,
        chunks: list[dict[str, object]],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        """Precalcola token, frequenze, lunghezze e IDF del corpus."""
        if k1 <= 0:
            raise ValueError("k1 deve essere maggiore di zero")
        if not 0 <= b <= 1:
            raise ValueError("b deve essere compreso tra 0 e 1")

        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.corpus_tokens = [tokenize(str(chunk["text"])) for chunk in chunks]
        self.term_frequencies = [Counter(tokens) for tokens in self.corpus_tokens]
        self.document_lengths = [len(tokens) for tokens in self.corpus_tokens]
        self.average_length = (
            sum(self.document_lengths) / len(self.document_lengths)
            if self.document_lengths
            else 0.0
        )

        # La document frequency conta in quanti documenti compare il termine,
        # non quante volte compare complessivamente.
        document_frequency: Counter[str] = Counter()
        postings: defaultdict[str, list[int]] = defaultdict(list)
        for index, tokens in enumerate(self.corpus_tokens):
            unique_terms = set(tokens)
            document_frequency.update(unique_terms)
            for term in unique_terms:
                postings[term].append(index)
        # L'indice inverso evita di calcolare BM25 su ogni chunk del corpus a
        # ogni domanda: vengono valutati soltanto i chunk che condividono
        # almeno un termine con la query.
        self.postings = dict(postings)

        corpus_size = len(chunks)
        self.idf = {
            term: math.log(
                1.0
                + (corpus_size - frequency + 0.5) / (frequency + 0.5)
            )
            for term, frequency in document_frequency.items()
        }

    def _score(self, query_tokens: list[str], index: int) -> float:
        """Calcola il punteggio BM25 di una query per un singolo chunk."""
        if not self.average_length:
            return 0.0

        frequencies = self.term_frequencies[index]
        document_length = self.document_lengths[index]
        score = 0.0

        # Una parola ripetuta nella query non deve essere contata più volte.
        for term in set(query_tokens):
            frequency = frequencies.get(term, 0)
            if frequency == 0:
                continue
            denominator = frequency + self.k1 * (
                1.0 - self.b + self.b * document_length / self.average_length
            )
            score += self.idf.get(term, 0.0) * (
                frequency * (self.k1 + 1.0) / denominator
            )
        return score

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        max_per_source: int | None = None,
    ) -> list[dict[str, object]]:
        """Ordina i chunk con almeno un termine condiviso con la domanda."""
        if top_k <= 0:
            raise ValueError("top_k deve essere maggiore di zero")
        if max_per_source is not None and max_per_source <= 0:
            raise ValueError("max_per_source deve essere positivo")

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        candidate_indexes: set[int] = set()
        for term in set(query_tokens):
            candidate_indexes.update(self.postings.get(term, ()))

        scored = [
            (index, self._score(query_tokens, index))
            for index in candidate_indexes
        ]
        scored = [item for item in scored if item[1] > 0.0]
        scored.sort(key=lambda item: (-item[1], str(self.chunks[item[0]]["chunk_id"])))

        selected: list[dict[str, object]] = []
        source_counts: dict[str, int] = {}
        for index, score in scored:
            source = str(self.chunks[index].get("source", ""))
            if (
                max_per_source is not None
                and source_counts.get(source, 0) >= max_per_source
            ):
                continue
            source_counts[source] = source_counts.get(source, 0) + 1
            selected.append(
                {
                    **self.chunks[index],
                    "rank": len(selected) + 1,
                    "bm25_score": score,
                }
            )
            if len(selected) >= top_k:
                break
        return selected
