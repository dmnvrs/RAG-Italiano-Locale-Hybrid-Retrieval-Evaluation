"""Esegue il benchmark usando artefatti isolati per ogni profilo.

Questo comando non sostituisce i moduli didattici: li orchestra passando sempre
percorsi espliciti. In questo modo domande ``brutal`` non possono essere
valutate accidentalmente contro chunk o indice ``standard``.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from src.embeddings import DEFAULT_MODEL
from src.reranker import DEFAULT_RERANKER_MODEL


PROJECT_ROOT = Path(__file__).resolve().parent
SAFE_NAME = re.compile(r"^[a-zA-Z0-9_-]+$")
DEFAULT_CANDIDATES = {"smoke": 50, "standard": 50, "brutal": 100}


@dataclass(frozen=True)
class RunPaths:
    """Tutti i percorsi appartenenti a una singola esecuzione."""

    root: Path
    data: Path
    questions: Path
    generation_manifest: Path
    chunks: Path
    embeddings: Path
    database: Path
    integrity_report: Path
    retrieval_report: Path
    retrieval_config: Path
    reranker_report: Path

    @classmethod
    def from_root(cls, root: Path) -> "RunPaths":
        return cls(
            root=root,
            data=root / "data",
            questions=root / "questions.json",
            generation_manifest=root / "generation_manifest.json",
            chunks=root / "chunks.jsonl",
            embeddings=root / "embeddings.jsonl",
            database=root / "chroma_db",
            integrity_report=root / "integrity_report.json",
            retrieval_report=root / "retrieval_report.json",
            retrieval_config=root / "retrieval_config.json",
            reranker_report=root / "reranker_report.json",
        )


def run(command: list[str], *, offline: bool) -> None:
    """Esegue una fase con lo stesso interprete Python del comando corrente."""
    environment = os.environ.copy()
    if offline:
        environment.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    print(f"\n$ {shlex.join(command)}", flush=True)
    subprocess.run(command, cwd=PROJECT_ROOT, env=environment, check=True)


def command(script: str, *arguments: object) -> list[str]:
    """Costruisce una riga di comando senza dipendere da python/conda globali."""
    return [sys.executable, str(PROJECT_ROOT / script), *(str(value) for value in arguments)]


def generate(args: argparse.Namespace, paths: RunPaths) -> None:
    """Genera un corpus nuovo, rifiutando di mescolare esecuzioni precedenti."""
    if paths.root.exists() and any(paths.root.iterdir()):
        if not args.reset:
            raise SystemExit(
                f"La cartella {paths.root} contiene già artefatti. "
                "Usare --reset per ricreare esclusivamente questa esecuzione."
            )
        shutil.rmtree(paths.root)
    paths.root.mkdir(parents=True, exist_ok=True)

    values: list[object] = [
        "--profile", args.profile,
        "--output-dir", paths.data,
        "--questions", paths.questions,
        "--manifest", paths.generation_manifest,
        "--clean",
    ]
    if args.documents is not None:
        values.extend(("--documents", args.documents))
    if args.sections is not None:
        values.extend(("--sections", args.sections))
    run(command("generate_stress_data.py", *values), offline=args.offline)


def chunk(args: argparse.Namespace, paths: RunPaths) -> None:
    """Crea i chunk soltanto dai documenti della stessa esecuzione."""
    run(
        command(
            "main.py",
            "--input-dir", paths.data,
            "--output", paths.chunks,
            "--chunk-size", args.chunk_size,
            "--chunk-overlap", args.chunk_overlap,
            "--document-context-chars", args.document_context_chars,
        ),
        offline=args.offline,
    )


def embed(args: argparse.Namespace, paths: RunPaths) -> None:
    """Genera gli embedding E5 in streaming."""
    run(
        command(
            "embed_chunks.py",
            "--input", paths.chunks,
            "--output", paths.embeddings,
            "--model", args.embedding_model,
            "--batch-size", args.embedding_batch_size,
        ),
        offline=args.offline,
    )


def index(args: argparse.Namespace, paths: RunPaths) -> None:
    """Ricrea l'indice HNSW, eliminando qualsiasi record obsoleto."""
    run(
        command(
            "index_chroma.py",
            "--input", paths.embeddings,
            "--database", paths.database,
            "--collection", args.collection,
            "--batch-size", args.index_batch_size,
        ),
        offline=args.offline,
    )


def verify(args: argparse.Namespace, paths: RunPaths) -> None:
    """Controlla corrispondenza di domande, chunk, embedding e collection."""
    run(
        command(
            "verify_artifacts.py",
            "--questions", paths.questions,
            "--chunks", paths.chunks,
            "--embeddings", paths.embeddings,
            "--database", paths.database,
            "--collection", args.collection,
            "--embedding-model", args.embedding_model,
            "--output", paths.integrity_report,
        ),
        offline=args.offline,
    )


def evaluate(args: argparse.Namespace, paths: RunPaths) -> None:
    """Confronta vector, BM25, RRF e routing adattivo."""
    run(
        command(
            "evaluate_retrieval.py",
            "--questions", paths.questions,
            "--chunks", paths.chunks,
            "--database", paths.database,
            "--collection", args.collection,
            "--embedding-model", args.embedding_model,
            "--candidate-k", args.candidate_k,
            "--output", paths.retrieval_report,
        ),
        offline=args.offline,
    )


def tune(args: argparse.Namespace, paths: RunPaths) -> None:
    """Seleziona i parametri soltanto dopo il controllo di integrità."""
    run(
        command(
            "tune_retrieval.py",
            "--questions", paths.questions,
            "--chunks", paths.chunks,
            "--database", paths.database,
            "--collection", args.collection,
            "--embedding-model", args.embedding_model,
            "--candidate-values", args.candidate_values,
            "--allow-unreviewed",
            "--output", paths.retrieval_config,
        ),
        offline=args.offline,
    )


def rerank(args: argparse.Namespace, paths: RunPaths) -> None:
    """Valuta il cross-encoder sulla strategia adattiva reale."""
    run(
        command(
            "evaluate_reranker.py",
            "--retriever", "adaptive",
            "--questions", paths.questions,
            "--chunks", paths.chunks,
            "--database", paths.database,
            "--collection", args.collection,
            "--embedding-model", args.embedding_model,
            "--reranker-model", args.reranker_model,
            "--candidate-k", args.candidate_k,
            "--batch-size", args.reranker_batch_size,
            "--allow-unreviewed",
            "--output", paths.reranker_report,
        ),
        offline=args.offline,
    )


def parse_args() -> argparse.Namespace:
    """Definisce fasi e parametri; nessun percorso viene scelto implicitamente."""
    parser = argparse.ArgumentParser(
        description="Benchmark riproducibile con artefatti isolati per profilo."
    )
    parser.add_argument(
        "stage",
        choices=("generate", "chunk", "embed", "index", "verify", "evaluate", "tune", "rerank", "all"),
    )
    parser.add_argument("--profile", choices=("smoke", "standard", "brutal"), default="smoke")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--artifacts-root", type=Path, default=Path("artifacts"))
    parser.add_argument("--documents", type=int, default=None)
    parser.add_argument("--sections", type=int, default=None)
    parser.add_argument("--chunk-size", type=int, default=700)
    parser.add_argument("--chunk-overlap", type=int, default=100)
    parser.add_argument("--document-context-chars", type=int, default=1_200)
    parser.add_argument("--embedding-model", default=DEFAULT_MODEL)
    parser.add_argument("--reranker-model", default=DEFAULT_RERANKER_MODEL)
    parser.add_argument("--embedding-batch-size", type=int, default=32)
    parser.add_argument("--index-batch-size", type=int, default=500)
    parser.add_argument("--reranker-batch-size", type=int, default=16)
    parser.add_argument("--candidate-k", type=int, default=None)
    parser.add_argument("--candidate-values", default="20,50,100")
    parser.add_argument("--collection", default=None)
    parser.add_argument("--reset", action="store_true")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Usa soltanto modelli già presenti nella cache locale.",
    )
    return parser.parse_args()


def main() -> None:
    """Esegue una fase oppure l'intera sequenza con verifica obbligatoria."""
    args = parse_args()
    run_name = args.run_name or args.profile
    if not SAFE_NAME.fullmatch(run_name):
        raise SystemExit("run-name può contenere soltanto lettere, numeri, _ e -")
    args.collection = args.collection or f"rag_{run_name.replace('-', '_')}"
    # Zero è un errore dell'utente e non deve essere confuso con l'assenza del
    # parametro. Soltanto None attiva il valore predefinito del profilo.
    if args.candidate_k is None:
        args.candidate_k = DEFAULT_CANDIDATES[args.profile]
    if args.chunk_size <= 0 or not 0 <= args.chunk_overlap < args.chunk_size:
        raise SystemExit("chunk-size deve essere > 0 e overlap compreso tra 0 e size-1")
    if args.document_context_chars < 0:
        raise SystemExit("document-context-chars non può essere negativo")
    if args.candidate_k <= 0:
        raise SystemExit("candidate-k deve essere maggiore di zero")

    root = args.artifacts_root
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    root = root.resolve()
    if root != PROJECT_ROOT and PROJECT_ROOT not in root.parents:
        raise SystemExit(
            "Per sicurezza artifacts-root deve trovarsi dentro la cartella del progetto"
        )
    paths = RunPaths.from_root(root / run_name)

    stages = (
        (generate, chunk, embed, index, verify, evaluate, tune, rerank)
        if args.stage == "all"
        else ({
            "generate": generate,
            "chunk": chunk,
            "embed": embed,
            "index": index,
            "verify": verify,
            "evaluate": evaluate,
            "tune": tune,
            "rerank": rerank,
        }[args.stage],)
    )
    for stage in stages:
        stage(args, paths)

    print(f"\nEsecuzione completata. Artefatti isolati in: {paths.root}")


if __name__ == "__main__":
    main()
