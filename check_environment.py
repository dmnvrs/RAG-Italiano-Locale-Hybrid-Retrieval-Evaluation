"""Controlla che il progetto usi la .venv e dipendenze compatibili.

Il controllo avviene prima di scaricare modelli o costruire indici, così un
terminale rimasto nell'ambiente globale Anaconda produce subito istruzioni
chiare invece di errori interni a Transformers o protobuf.
"""

from __future__ import annotations

import importlib
import os
import platform
import sys
from importlib import metadata
from pathlib import Path


TESTED_VERSIONS = {
    "numpy": "1.26.4",
    "sentence-transformers": "5.6.0",
    "transformers": "5.14.1",
    "torch": "2.13.0",
    "chromadb": "1.5.9",
    "ollama": "0.6.2",
    "protobuf": "7.35.1",
}


def main() -> None:
    """Valida interprete, ambiente virtuale, import e versioni installate."""
    executable = Path(sys.executable).resolve()
    in_virtual_environment = sys.prefix != sys.base_prefix
    if not in_virtual_environment and not os.environ.get("CI"):
        raise SystemExit(
            "ERRORE: il terminale non sta usando la .venv del progetto.\n"
            "Eseguire, dalla cartella del progetto:\n"
            "  python3.11 -m venv .venv\n"
            "  source .venv/bin/activate\n"
            "  python -m pip install -r requirements.txt -c constraints-tested.txt"
        )

    failures: list[str] = []
    # Gli import più importanti vengono eseguiti davvero: conoscere soltanto
    # la versione installata non rileverebbe dipendenze binarie incompatibili.
    for module_name in ("numpy", "sentence_transformers", "transformers", "chromadb", "ollama"):
        try:
            importlib.import_module(module_name)
        except Exception as exc:  # noqa: BLE001 - diagnostica intenzionale
            failures.append(f"{module_name}: {type(exc).__name__}: {exc}")

    print(f"Python: {platform.python_version()}")
    print(f"Interprete: {executable}")
    print("Ambiente virtuale: OK")
    for distribution, expected_version in TESTED_VERSIONS.items():
        try:
            version = metadata.version(distribution)
        except metadata.PackageNotFoundError:
            version = "NON INSTALLATO"
            failures.append(f"{distribution}: non installato")
        if version != "NON INSTALLATO" and version != expected_version:
            failures.append(
                f"{distribution}: versione {version}, verificata {expected_version}"
            )
        print(f"{distribution}: {version} (verificata: {expected_version})")

    if failures:
        print("\nDipendenze non valide:")
        for failure in failures:
            print(f"- {failure}")
        raise SystemExit(
            "\nRicreare la .venv e installare con requirements.txt + "
            "constraints-tested.txt."
        )
    print("\nAmbiente verificato: tutti gli import principali funzionano.")


if __name__ == "__main__":
    main()
