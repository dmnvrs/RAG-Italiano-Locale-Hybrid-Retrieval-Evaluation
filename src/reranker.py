"""Cross-encoder reranker per riordinare un insieme limitato di candidati.

Il bi-encoder E5 codifica domanda e chunk separatamente ed è veloce su tutto il
corpus. Il cross-encoder legge invece ogni coppia domanda–chunk congiuntamente:
è più costoso, quindi viene applicato soltanto ai candidati già recuperati.
"""

from __future__ import annotations

from typing import Protocol, Sequence


DEFAULT_RERANKER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
DEFAULT_RERANKER_REVISION = "1427fd652930e4ba29e8149678df786c240d8825"


class PairScorer(Protocol):
    """Interfaccia minima di CrossEncoder, sostituibile nei test."""

    def predict(
        self,
        sentences: Sequence[tuple[str, str]],
        *,
        batch_size: int,
        show_progress_bar: bool,
    ) -> object: ...


def load_cross_encoder(model_name: str = DEFAULT_RERANKER_MODEL) -> PairScorer:
    """Carica il cross-encoder e produce un errore operativo comprensibile."""
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        raise RuntimeError(
            "Il reranker richiede sentence-transformers in un ambiente "
            "virtuale compatibile. Installare requirements.txt con "
            "constraints-tested.txt."
        ) from exc
    try:
        revision = (
            DEFAULT_RERANKER_REVISION
            if model_name == DEFAULT_RERANKER_MODEL
            else None
        )
        return CrossEncoder(model_name, revision=revision)
    except OSError as exc:
        raise RuntimeError(
            f"Impossibile caricare il reranker {model_name!r}. Alla prima "
            "esecuzione serve la rete; in modalità offline il modello deve "
            "essere già nella cache locale."
        ) from exc


def _scores_to_list(scores: object) -> list[float]:
    """Converte array NumPy, tensori o liste in valori float Python."""
    if hasattr(scores, "tolist"):
        scores = scores.tolist()
    result: list[float] = []
    for value in scores:  # type: ignore[union-attr]
        # Alcuni modelli restituiscono una lista con un solo logit per coppia.
        if isinstance(value, (list, tuple)):
            value = value[0]
        result.append(float(value))
    return result


def rerank_results(
    question: str,
    candidates: list[dict[str, object]],
    scorer: PairScorer,
    *,
    top_k: int = 5,
    batch_size: int = 16,
) -> list[dict[str, object]]:
    """Assegna score cross-encoder e restituisce i migliori chunk."""
    if top_k <= 0 or batch_size <= 0:
        raise ValueError("top_k e batch_size devono essere maggiori di zero")
    if not candidates:
        return []

    pairs = []
    for candidate in candidates:
        text = str(candidate["text"])
        context = str(candidate.get("document_context", "")).strip()
        passage = (
            f"PASSAGGIO:\n{text}\n\nCONTESTO DEL DOCUMENTO:\n{context}"
            if context
            else text
        )
        pairs.append((question, passage))
    raw_scores = scorer.predict(
        pairs,
        batch_size=batch_size,
        show_progress_bar=False,
    )
    scores = _scores_to_list(raw_scores)
    if len(scores) != len(candidates):
        raise ValueError("Il numero di score non coincide con i candidati")

    reranked = [
        {
            **candidate,
            "retrieval_rank": int(candidate.get("rank", position)),
            "rerank_score": score,
        }
        for position, (candidate, score) in enumerate(
            zip(candidates, scores),
            start=1,
        )
    ]
    # A parità di score manteniamo prima il candidato meglio classificato dal
    # retriever, poi chunk_id per garantire risultati deterministici.
    reranked.sort(
        key=lambda item: (
            -float(item["rerank_score"]),
            int(item["retrieval_rank"]),
            str(item["chunk_id"]),
        )
    )
    selected = reranked[:top_k]
    for rank, item in enumerate(selected, start=1):
        item["rank"] = rank
    return selected
