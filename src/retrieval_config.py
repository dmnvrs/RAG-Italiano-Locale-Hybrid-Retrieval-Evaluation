"""Configurazione serializzabile prodotta dall'auto-tuning del retrieval."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class RetrievalConfig:
    """Parametri scelti su un dataset di valutazione, non scritti a mano."""

    vector_weight: float = 1.0
    bm25_weight: float = 1.0
    rrf_k: int = 60
    candidate_k: int = 20
    final_k: int = 5
    objective: str = "category_macro(0.4*mrr+0.3*recall@5+0.3*ndcg@5)"
    validation_score: float | None = None
    embedding_model: str | None = None
    corpus_fingerprint: str | None = None
    chunk_count: int | None = None
    chunk_size: int | None = None
    chunk_overlap: int | None = None
    schema_version: int = 2

    def __post_init__(self) -> None:
        """Rifiuta configurazioni che produrrebbero retrieval ambiguo o nullo."""
        weights = (float(self.vector_weight), float(self.bm25_weight))
        if any(not math.isfinite(weight) or weight < 0 for weight in weights):
            raise ValueError("I pesi devono essere finiti e non negativi")
        if weights == (0.0, 0.0):
            raise ValueError("Almeno un retriever deve avere peso maggiore di zero")
        if self.rrf_k < 0:
            raise ValueError("rrf_k non può essere negativo")
        if self.candidate_k < 1:
            raise ValueError("candidate_k deve essere almeno 1")
        if not 1 <= self.final_k <= self.candidate_k:
            raise ValueError("final_k deve essere tra 1 e candidate_k")
        if self.validation_score is not None and not math.isfinite(self.validation_score):
            raise ValueError("validation_score deve essere finito")
        if self.chunk_count is not None and self.chunk_count < 1:
            raise ValueError("chunk_count deve essere positivo")
        if self.chunk_size is not None and self.chunk_size < 1:
            raise ValueError("chunk_size deve essere positivo")
        if self.chunk_overlap is not None and self.chunk_overlap < 0:
            raise ValueError("chunk_overlap non può essere negativo")
        if (
            self.chunk_size is not None
            and self.chunk_overlap is not None
            and self.chunk_overlap >= self.chunk_size
        ):
            raise ValueError("chunk_overlap deve essere minore di chunk_size")

    def save(self, path: Path) -> None:
        """Salva la configurazione in JSON leggibile e versionabile."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(asdict(self), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def validate_provenance(
        self,
        *,
        embedding_model: str,
        corpus_fingerprint: str,
        chunk_count: int,
    ) -> None:
        """Impedisce di applicare il tuning a modello o corpus differenti."""
        checks = (
            ("embedding_model", self.embedding_model, embedding_model),
            ("corpus_fingerprint", self.corpus_fingerprint, corpus_fingerprint),
            ("chunk_count", self.chunk_count, chunk_count),
        )
        for label, stored, actual in checks:
            # Le configurazioni storiche senza provenance restano leggibili,
            # ma non possono essere considerate verificate.
            if stored is None:
                raise ValueError(
                    f"La configurazione non contiene {label}; rieseguire il tuning"
                )
            if str(stored) != str(actual):
                raise ValueError(
                    f"Configurazione non coerente per {label}: "
                    f"atteso {stored!r}, trovato {actual!r}"
                )

    @classmethod
    def load(cls, path: Path) -> "RetrievalConfig":
        """Carica una configurazione precedentemente selezionata."""
        if not path.exists():
            raise FileNotFoundError(
                f"Configurazione non trovata: {path}. "
                "Eseguire prima tune_retrieval.py."
            )
        return cls(**json.loads(path.read_text(encoding="utf-8")))
