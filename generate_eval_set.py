"""Genera domande candidate dai veri chunk usando Ollama.

Il dataset risultante è un bootstrap: ogni voce è marcata ``approved=false``.
La revisione umana resta necessaria per evitare domande ambigue o etichette
circolari create dallo stesso modello che verrà poi valutato.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.embeddings import load_chunks_jsonl
from src.generator import (
    DEFAULT_OLLAMA_HOST,
    DEFAULT_OLLAMA_MODEL,
    create_ollama_client,
)


def parse_args() -> argparse.Namespace:
    """Configura corpus, campionamento, Ollama e file di destinazione."""
    parser = argparse.ArgumentParser(
        description="Genera un dataset candidato di domande dai chunk."
    )
    parser.add_argument("--chunks", type=Path, default=Path("output/chunks.jsonl"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("tests/autotune_questions.json"),
    )
    parser.add_argument("--questions-per-source", type=int, default=2)
    parser.add_argument("--ollama-model", default=DEFAULT_OLLAMA_MODEL)
    parser.add_argument("--ollama-host", default=DEFAULT_OLLAMA_HOST)
    return parser.parse_args()


def select_chunks(
    chunks: list[dict[str, object]],
    questions_per_source: int,
) -> list[dict[str, object]]:
    """Campiona chunk distribuiti lungo ciascun documento."""
    if questions_per_source <= 0:
        raise ValueError("questions_per_source deve essere maggiore di zero")

    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for chunk in chunks:
        grouped[str(chunk["source"])].append(chunk)

    selected: list[dict[str, object]] = []
    for source in sorted(grouped):
        source_chunks = sorted(
            grouped[source],
            key=lambda item: int(item["chunk_index"]),
        )
        if questions_per_source == 1:
            positions = [len(source_chunks) // 2]
        else:
            positions = [
                round(index * (len(source_chunks) - 1) / (questions_per_source - 1))
                for index in range(questions_per_source)
            ]
        selected.extend(source_chunks[position] for position in sorted(set(positions)))
    return selected


def generate_question(client: Any, model: str, chunk: dict[str, object]) -> dict[str, str]:
    """Chiede a Ollama una domanda e una risposta strettamente supportate."""
    prompt = f"""Crea UNA domanda realistica in italiano, risolvibile esclusivamente
dal passaggio seguente. Formula una parafrasi: non copiare un'intera frase.
Restituisci soltanto JSON con le chiavi "question" e "expected_answer".
La risposta deve essere breve e interamente supportata dal passaggio.

PASSAGGIO:
{chunk['text']}
"""
    response = client.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        format="json",
        stream=False,
        options={"temperature": 0.2},
    )
    content = getattr(getattr(response, "message", None), "content", None)
    if content is None and isinstance(response, dict):
        content = response["message"]["content"]
    data = json.loads(str(content))
    if not data.get("question") or not data.get("expected_answer"):
        raise ValueError("Ollama non ha restituito question ed expected_answer")
    return {
        "question": str(data["question"]),
        "expected_answer": str(data["expected_answer"]),
    }


def main() -> None:
    """Genera il dataset candidato e lo salva per la revisione."""
    args = parse_args()
    chunks = load_chunks_jsonl(args.chunks)
    selected = select_chunks(chunks, args.questions_per_source)
    client = create_ollama_client(args.ollama_host)

    dataset: list[dict[str, object]] = []
    for number, chunk in enumerate(selected, start=1):
        generated = generate_question(client, args.ollama_model, chunk)
        dataset.append(
            {
                "question_id": f"auto_{number:05d}",
                "question": generated["question"],
                "expected_answer": generated["expected_answer"],
                "expected_source": chunk["source"],
                # Le metriche danno precedenza a questo campo: viene valutato
                # il passaggio che contiene davvero la risposta, non un chunk
                # qualsiasi proveniente dallo stesso file.
                "relevant_chunk_ids": [chunk["chunk_id"]],
                "seed_chunk_id": chunk["chunk_id"],
                "approved": False,
            }
        )
        print(f"[{number}/{len(selected)}] {chunk['source']}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(dataset, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nDomande generate: {len(dataset)}")
    print(f"Dataset da revisionare: {args.output.resolve()}")
    print("Impostare approved=true soltanto dopo la verifica umana.")


if __name__ == "__main__":
    main()
