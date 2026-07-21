"""Genera un corpus sintetico di test per stress test riproducibili.

Il dominio scelto per i soli dati di test è quello delle procedure finanziarie.
I documenti sono fittizi e costruiti deterministicamente: codici, soglie,
prodotti e scadenze non rappresentano procedure reali. Il sistema RAG resta
generico e può indicizzare corpus appartenenti a qualunque dominio.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


# Profili riproducibili. ``standard`` è abbastanza grande da evidenziare
# differenze fra retriever senza rendere proibitiva una prova su laptop.
# ``brutal`` è pensato per una macchina con tempo, RAM e spazio adeguati.
STRESS_PROFILES = {
    "smoke": {"documents": 36, "sections": 15},
    "standard": {"documents": 120, "sections": 60},
    "brutal": {"documents": 500, "sections": 100},
}


# Ogni tupla definisce dominio, nome del servizio e attività principale.
TOPICS = [
    ("credito al consumo", "CrediNova", "valutazione della capacità di rimborso"),
    ("conto corrente", "ContoAurora", "apertura e gestione del rapporto"),
    ("antiriciclaggio", "AML-Segnale", "analisi delle operazioni anomale"),
    ("mutuo ipotecario", "CasaSerena", "istruttoria e perizia immobiliare"),
    ("pagamenti SEPA", "EuroFlusso", "esecuzione dei bonifici europei"),
    ("carte di pagamento", "CartaOrizzonte", "emissione e blocco della carta"),
    ("reclami", "AscoltoCliente", "ricezione e risposta ai reclami"),
    ("depositi vincolati", "DepositoFuturo", "costituzione e svincolo del deposito"),
    ("finanza sostenibile", "ProgettoVerde", "classificazione degli investimenti"),
    ("adeguata verifica", "KYC-Chiaro", "identificazione della clientela"),
    ("rischio operativo", "OperazioneSicura", "registrazione degli eventi di perdita"),
    ("protezione dei dati", "DatoProtetto", "gestione delle richieste degli interessati"),
]

# Parafrasi volutamente diverse dalle intestazioni dei documenti. Servono a
# verificare la ricerca semantica senza regalare a BM25 gli stessi termini.
TOPIC_PARAPHRASES = [
    "prestiti personali destinati alle famiglie",
    "gestione del rapporto usato per operazioni quotidiane",
    "contrasto all'impiego di denaro di provenienza illecita",
    "finanziamento garantito da un immobile",
    "trasferimenti di denaro nell'area europea",
    "strumenti elettronici usati per acquisti e prelievi",
    "contestazioni presentate dagli utenti",
    "somme bloccate fino a una scadenza concordata",
    "investimenti valutati secondo criteri ambientali",
    "riconoscimento e controllo dell'identità dell'utente",
    "eventi interni capaci di provocare perdite",
    "diritti delle persone sulle informazioni che le riguardano",
]


# Le fasi vengono ruotate tra le sezioni per creare documenti lunghi ma non
# perfettamente identici.
PROCEDURES = [
    "ricezione della richiesta e verifica preliminare",
    "controllo della completezza documentale",
    "registrazione nel sistema gestionale",
    "riesame da parte del responsabile",
    "gestione delle eccezioni motivate",
    "comunicazione dell'esito al richiedente",
    "conservazione delle evidenze",
    "monitoraggio periodico del rapporto",
    "rettifica dei dati inesatti",
    "chiusura della pratica e archiviazione",
]

# Coppie testo/query con sinonimi: il documento usa la prima formulazione,
# mentre la domanda semantica usa la seconda.
CHANNELS = [
    ("applicazione mobile", "app per smartphone"),
    ("sportello fisico", "filiale"),
    ("portale web", "sito internet"),
    ("contatto telefonico", "chiamata"),
    ("posta certificata", "messaggio PEC"),
    ("rete di consulenti", "consulente"),
]

CUSTOMERS = [
    ("microimpresa", "piccolissima azienda"),
    ("persona pensionata", "cliente in pensione"),
    ("lavoratore autonomo", "professionista indipendente"),
    ("società cooperativa", "cooperativa"),
    ("ente non profit", "organizzazione senza scopo di lucro"),
    ("cliente minorenne", "persona sotto i diciotto anni"),
]

# Un quarto asse rende univoche oltre 432 combinazioni senza usare il numero
# dell'edizione come scorciatoia. Il documento e la domanda usano parafrasi
# differenti della stessa situazione.
SCENARIOS = [
    ("manca un allegato obbligatorio", "un documento richiesto non è stato consegnato"),
    ("il recapito dichiarato è cambiato", "l'indirizzo di contatto non è più aggiornato"),
    ("la richiesta è stata inviata due volte", "la stessa pratica risulta duplicata"),
    ("serve la firma di un secondo referente", "occorre l'approvazione di un altro incaricato"),
    ("il sistema segnala dati incoerenti", "le informazioni registrate non coincidono"),
    ("la pratica viene riaperta dopo la chiusura", "un fascicolo concluso deve essere riesaminato"),
    ("la scadenza cade in un giorno festivo", "il termine termina quando gli uffici sono chiusi"),
    ("il richiedente revoca il consenso", "l'autorizzazione precedentemente fornita viene ritirata"),
    ("un controllo automatico non è disponibile", "la verifica informatica è temporaneamente fuori servizio"),
    ("la comunicazione torna al mittente", "il messaggio non raggiunge il destinatario"),
    ("il responsabile richiede un'integrazione", "il supervisore domanda informazioni aggiuntive"),
    ("la pratica coinvolge più intestatari", "sono presenti diversi soggetti titolari"),
    ("un dato storico deve essere corretto", "un'informazione archiviata risulta inesatta"),
    ("la richiesta arriva fuori orario", "l'invio avviene dopo la chiusura del servizio"),
    ("è necessario trasferire il fascicolo", "la pratica deve passare a un'altra unità operativa"),
]

GENERATED_NAME = re.compile(r"^pr-\d{3,}-\d{4}\.txt$")


def build_multi_document_question(
    topic_number: int,
    topic: str,
    sources: list[str],
) -> dict[str, object]:
    """Crea una query multi-documento che identifica tutte le fonti attese.

    Chiedere genericamente le "prime" procedure renderebbe l'etichetta
    ambigua: l'ordine di generazione non è una proprietà semantica del corpus.
    Gli identificativi espliciti rendono invece verificabile la copertura dei
    cinque documenti richiesti.
    """
    selected_sources = sources[:5]
    identifiers = [Path(source).stem.upper() for source in selected_sources]
    return {
        "question_id": f"q_multi_{topic_number:03d}",
        "category": "multi_document",
        "question": (
            f"Confronta le procedure {', '.join(identifiers)} relative a "
            f"{topic} e recupera almeno un passaggio da ciascun documento."
        ),
        "relevant_sources": selected_sources,
    }


def prepare_output_directory(output_dir: Path, *, clean: bool) -> None:
    """Pulisce solo file generati e rifiuta qualunque TXT estraneo."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if clean:
        for old_document in output_dir.rglob("pr-*.txt"):
            old_document.unlink()
    unexpected = [
        path
        for path in output_dir.rglob("*.txt")
        if path.parent != output_dir or not GENERATED_NAME.fullmatch(path.name)
    ]
    if unexpected:
        listed = "\n".join(f"- {path}" for path in unexpected[:10])
        raise ValueError(
            "La cartella contiene file TXT estranei al benchmark:\n"
            f"{listed}\nUsare una output-dir dedicata e vuota."
        )


def build_document(index: int, sections: int) -> tuple[str, dict[str, object]]:
    """Costruisce un documento e le due domande associate alla sua fonte."""
    topic_index = index % len(TOPICS)
    topic, base_name, activity = TOPICS[topic_index]
    topic_paraphrase = TOPIC_PARAPHRASES[topic_index]
    edition = index // len(TOPICS) + 1
    product = f"{base_name} Edizione {edition}"
    code = f"PR-{index + 1:03d}-{2026 + edition}"
    threshold = 7_500 + index * 375
    threshold_text = f"{threshold:,}".replace(",", ".")
    deadline = 12 + (index * 7) % 79
    retention = 5 + index % 6
    approval_level = ["responsabile di filiale", "ufficio compliance", "comitato rischi"][
        index % 3
    ]
    # Indici mixed-radix: ogni documento riceve una tupla distinta
    # topic/canale/cliente/scenario per almeno 6.480 documenti.
    channel_text, channel_query = CHANNELS[(index // len(TOPICS)) % len(CHANNELS)]
    customer_text, customer_query = CUSTOMERS[
        (index // (len(TOPICS) * len(CHANNELS))) % len(CUSTOMERS)
    ]
    scenario_text, scenario_query = SCENARIOS[
        (
            index
            // (len(TOPICS) * len(CHANNELS) * len(CUSTOMERS))
        )
        % len(SCENARIOS)
    ]

    header = f"""POLICY FITTIZIA — {topic.upper()}

Documento: Procedura {product}
Codice procedura: {code}
Versione: {edition}.0

SCOPO E CAMPO DI APPLICAZIONE

La presente procedura disciplina {activity} per il servizio fittizio
{product}. La soglia operativa specifica è pari a {threshold_text} euro.
Il termine massimo per completare la pratica è di {deadline} giorni solari.
Le evidenze devono essere conservate per {retention} anni. Ogni eccezione
richiede l'approvazione del {approval_level}.

Questi valori appartengono esclusivamente al documento {code} e non devono
essere estesi ad altri prodotti o ad altre versioni della procedura.

CASO OPERATIVO DISTINTIVO

La procedura si applica in modo specifico alle richieste provenienti da una
{customer_text} attraverso {channel_text}. Questa combinazione di clientela e
canale identifica il caso operativo distintivo del documento {code}.

In questo caso operativo {scenario_text}. La situazione descritta costituisce
un elemento distintivo della procedura {code}.
"""

    # Ogni sezione ripete i fatti identificativi e aggiunge testo procedurale:
    # questo simula manuali lunghi con molto contenuto semanticamente simile.
    body: list[str] = [header]
    for section_number in range(1, sections + 1):
        procedure = PROCEDURES[(index + section_number) % len(PROCEDURES)]
        next_procedure = PROCEDURES[(index + section_number + 3) % len(PROCEDURES)]
        body.append(
            f"""
SEZIONE {section_number:03d} — {procedure.upper()}

Per {product}, la fase di {procedure} deve essere svolta secondo il codice
{code}. L'operatore confronta i dati della pratica con le informazioni
disponibili, annota l'esito del controllo e segnala eventuali incongruenze.
Il controllo non può essere sostituito da una dichiarazione informale.

Quando emerge un'anomalia, la lavorazione viene sospesa e assegnata al
{approval_level}. La motivazione, la data e l'identificativo dell'operatore
sono registrati nel fascicolo. Il termine ordinario resta di {deadline} giorni
solari, salvo sospensioni documentate.

La successiva fase di {next_procedure} utilizza le stesse evidenze, ma richiede
una verifica autonoma. Per importi superiori a {threshold_text} euro è necessario
un controllo aggiuntivo. La documentazione relativa a {product} viene
conservata per {retention} anni e poi sottoposta alle regole di scarto.

Esempio fittizio {section_number:03d}: una richiesta incompleta non viene
approvata automaticamente. L'operatore elenca gli elementi mancanti, informa
il richiedente e mantiene traccia della comunicazione nel sistema.
"""
        )

    document = "\n".join(body).strip() + "\n"
    # La prima domanda favorisce il matching esatto; la seconda è più
    # descrittiva. Entrambe indicano la fonte attesa per la valutazione.
    questions = [
        {
            "question_id": f"q_{index + 1:03d}_code",
            "category": "exact",
            "question": f"Qual è la soglia prevista dalla procedura {code}?",
            "expected_source": f"{code.lower()}.txt",
        },
        {
            "question_id": f"q_{index + 1:03d}_semantic",
            "category": "semantic",
            "question": (
                f"Una {customer_query} usa {channel_query}. Quale documento "
                f"si applica al servizio dedicato a {topic_paraphrase} quando "
                f"{scenario_query}?"
            ),
            "expected_source": f"{code.lower()}.txt",
        },
    ]
    return document, {"questions": questions}


def parse_args() -> argparse.Namespace:
    """Espone profili riproducibili e override numerici espliciti."""
    parser = argparse.ArgumentParser(
        description="Genera un corpus documentale fittizio per stress test."
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/smoke/data")
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=Path("artifacts/smoke/questions.json"),
    )
    parser.add_argument(
        "--profile",
        choices=tuple(STRESS_PROFILES),
        default="smoke",
        help="smoke=36x15, standard=120x60, brutal=500x100",
    )
    parser.add_argument(
        "--documents",
        type=int,
        default=None,
        help="Sovrascrive il numero di documenti del profilo.",
    )
    parser.add_argument(
        "--sections",
        type=int,
        default=None,
        help="Sovrascrive il numero di sezioni del profilo.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("artifacts/smoke/generation_manifest.json"),
        help="Salva dimensioni e parametri esatti del corpus generato.",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Rimuove ricorsivamente soltanto i precedenti file pr-*.txt.",
    )
    return parser.parse_args()


def main() -> None:
    """Scrive corpus TXT e dataset JSON delle domande."""
    args = parse_args()
    profile = STRESS_PROFILES[args.profile]
    documents = args.documents if args.documents is not None else profile["documents"]
    sections = args.sections if args.sections is not None else profile["sections"]
    if documents <= 0 or sections <= 0:
        raise SystemExit("documents e sections devono essere maggiori di zero")
    semantic_capacity = len(TOPICS) * len(CHANNELS) * len(CUSTOMERS) * len(SCENARIOS)
    if documents > semantic_capacity:
        raise SystemExit(
            f"Il generatore garantisce query semantiche univoche fino a "
            f"{semantic_capacity} documenti"
        )

    try:
        prepare_output_directory(args.output_dir, clean=args.clean)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    all_questions: list[dict[str, object]] = []
    sources_by_topic: dict[str, list[str]] = {}
    total_chars = 0
    total_words = 0

    for index in range(documents):
        document, metadata = build_document(index, sections)
        code = f"pr-{index + 1:03d}-{2027 + index // len(TOPICS)}"
        path = args.output_dir / f"{code}.txt"
        path.write_text(document, encoding="utf-8")
        total_chars += len(document)
        total_words += len(document.split())
        all_questions.extend(metadata["questions"])  # type: ignore[arg-type]
        topic = TOPICS[index % len(TOPICS)][0]
        sources_by_topic.setdefault(topic, []).append(path.name)

    # Queste domande rendono Recall@k, Precision@k, F1@k, MAP e nDCG
    # realmente distinti da Hit@k: la risposta corretta richiede infatti il
    # recupero di tutte le edizioni che trattano lo stesso dominio.
    for topic_number, (topic, sources) in enumerate(sources_by_topic.items(), start=1):
        if len(sources) < 2:
            continue
        all_questions.append(
            build_multi_document_question(topic_number, topic, sources)
        )

    args.questions.parent.mkdir(parents=True, exist_ok=True)
    args.questions.write_text(
        json.dumps(all_questions, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    generated_files = sorted(args.output_dir.glob("pr-*.txt"))
    all_txt_files = sorted(args.output_dir.rglob("*.txt"))
    if len(generated_files) != documents or generated_files != all_txt_files:
        raise SystemExit(
            "Il corpus non è isolato: numero o posizione dei TXT non coincide "
            "con questa generazione. Rieseguire con --clean in una cartella dedicata."
        )
    manifest = {
        "profile": args.profile,
        "document_count": documents,
        "sections_per_document": sections,
        "generated_file_count": len(generated_files),
        "question_count": len(all_questions),
        "question_categories": {
            category: sum(item.get("category") == category for item in all_questions)
            for category in ("exact", "semantic", "multi_document")
        },
        "character_count": total_chars,
        "word_count": total_words,
        "size_bytes": sum(path.stat().st_size for path in generated_files),
        "generator_is_deterministic": True,
        "test_domain": "procedure finanziarie sintetiche",
        "rag_domain": "generico",
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Profilo: {args.profile}")
    print(f"Documenti generati: {documents}")
    print(f"Sezioni per documento: {sections}")
    print(f"Caratteri complessivi: {total_chars:,}".replace(",", "."))
    print(f"Parole complessive: {total_words:,}".replace(",", "."))
    print(f"Domande di valutazione: {len(all_questions)}")
    print(f"Corpus: {args.output_dir.resolve()}")
    print(f"Dataset: {args.questions.resolve()}")
    print(f"Manifest: {args.manifest.resolve()}")


if __name__ == "__main__":
    main()
