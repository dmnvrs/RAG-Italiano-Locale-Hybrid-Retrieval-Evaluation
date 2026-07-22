# RAG italiano locale

> Pipeline RAG modulare e interamente locale per interrogare documenti italiani con ricerca vettoriale, BM25, RRF, citazioni e benchmark riproducibili.

## Panoramica

Il progetto è un assistente documentale che utilizza una raccolta di file `.txt` ed è capace di:

- recuperare passaggi semanticamente pertinenti anche in presenza di parafrasi;
- riconoscere codici, sigle, numeri e riferimenti esatti;
- generare risposte in italiano tramite un modello locale;
- citare il file e il chunk utilizzati;
- confrontare vector search, BM25, RRF e routing adattivo;
- verificare che chunk, embedding e indice appartengano allo stesso corpus.

Il software è generico. I documenti finanziari prodotti dal benchmark sono esclusivamente dati sintetici di test.

## Stato del progetto

| Componente | Stato |
|---|---|
| Ingestione TXT UTF-8 | Verificata |
| Normalizzazione Unicode NFC | Verificata |
| Chunking con overlap e offset | Verificato |
| Embedding multilingue E5 | Verificati |
| ChromaDB con indice HNSW | Verificato |
| BM25 | Verificato |
| Weighted RRF e routing adattivo | Verificati |
| Generazione locale con Gemma 3 | Verificata |
| Citazioni `file + chunk_id` | Verificate |
| Test automatici | 60 superati |
| PDF, Word e OCR | Sviluppo futuro |

## Indice

- [Come funziona](#come-funziona)
- [Tecnologie utilizzate](#tecnologie-utilizzate)
- [Quick start](#quick-start)
- [Esempio completo](#esempio-completo)
- [Benchmark](#benchmark)
- [Risultati verificati](#risultati-verificati)
- [Organizzazione del progetto](#organizzazione-del-progetto)
- [Comandi disponibili](#comandi-disponibili)
- [Configurazione](#configurazione)
- [Limiti e sviluppi futuri](#limiti-e-sviluppi-futuri)

## Come funziona

```text
File TXT UTF-8
    ↓
Normalizzazione Unicode NFC
    ↓
Chunk con overlap, offset, fonte e contesto documentale
    ↓
Embedding multilingual-e5-base
    ↓
ChromaDB / HNSW
    ↓
Routing della domanda
    ├── query descrittiva → ricerca vettoriale
    └── query con codice  → vector + BM25 + Weighted RRF + exact-match boost
    ↓
Top-k chunk
    ↓
Cross-encoder opzionale, soltanto se validato
    ↓
Gemma 3 tramite Ollama
    ↓
Risposta in italiano con citazioni
```

### Esempio di routing

Domanda descrittiva:

```text
Come viene gestita una richiesta incompleta?
```

Il sistema privilegia la ricerca vettoriale, utile per sinonimi e parafrasi.

Domanda con identificativo:

```text
Qual è la soglia prevista dalla procedura PR-001-2027?
```

Il sistema combina HNSW e BM25 tramite Weighted RRF e assegna priorità ai chunk che contengono realmente il codice richiesto.

## Tecnologie utilizzate

| Tecnologia | Ruolo |
|---|---|
| Python 3.11 | Orchestrazione e implementazione modulare |
| `multilingual-e5-base` | Embedding multilingue da 768 dimensioni |
| ChromaDB | Database vettoriale locale |
| HNSW | Ricerca approssimata dei vettori più vicini |
| BM25 | Ricerca lessicale di termini, codici e numeri |
| Reciprocal Rank Fusion | Fusione delle classifiche vector e BM25 |
| Cross-encoder | Reranking sperimentale dei candidati |
| Ollama | Esecuzione locale del modello generativo |
| Gemma 3 4B | Generazione della risposta in italiano |
| JSONL | Persistenza progressiva di chunk ed embedding |
| SHA-256 | Verifica di coerenza degli artefatti |
| `unittest` | Test automatici deterministici |

Le revisioni predefinite di E5 e del cross-encoder sono bloccate ai commit verificati, evitando cambiamenti silenziosi dei modelli.

## Quick start

### 1. Creare l’ambiente virtuale

È raccomandato Python 3.11. Non utilizzare l’ambiente globale Anaconda.

```bash
cd /percorso/del/progetto
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt -c constraints-tested.txt
```

Verificare l’installazione:

```bash
python check_environment.py
python -m pip check
python -m unittest discover -s tests -v
```

Risultato atteso:

```text
Ran 60 tests
OK
```

### 2. Preparare Ollama

Ollama deve essere installato separatamente. Il pacchetto Python `ollama` è soltanto il client.

In un secondo terminale:

```bash
ollama serve
ollama pull gemma3:4b
```

Su macOS l’applicazione Ollama potrebbe avere già avviato il servizio. In tal caso `ollama serve` non è necessario.

### 3. Indicizzare i documenti

Inserire i file `.txt` UTF-8 dentro `data/`, anche in sottocartelle, quindi eseguire:

```bash
python main.py
python embed_chunks.py
python index_chroma.py
```

La pipeline produce:

```text
data/*.txt
    ↓
output/chunks.jsonl
    ↓
output/embeddings.jsonl
    ↓
chroma_db/
```

### 4. Fare una domanda

```bash
python ask_adaptive.py "Quali documenti servono per aprire un conto?"
```

Per visualizzare anche il contesto passato a Gemma:

```bash
python ask_adaptive.py \
  "Quali documenti servono per aprire un conto?" \
  --show-context
```

## Esempio completo

Documento `data/conti.txt`:

```text
Per aprire un conto corrente il cliente presenta un documento di identità
valido e il codice fiscale.
```

Domanda:

```bash
python ask_adaptive.py "Quali documenti servono per aprire un conto?"
```

Esempio di risposta:

```text
Per aprire un conto corrente sono necessari un documento di identità valido e
il codice fiscale [conti.txt, doc_35eb43ef8fb9_chunk_0000].
```

La citazione identifica esattamente il file e il passaggio utilizzati.

## Dati conservati per ogni chunk

```json
{
  "chunk_id": "doc_35eb43ef8fb9_chunk_0000",
  "document_id": "doc_35eb43ef8fb9",
  "source": "conti.txt",
  "chunk_index": 0,
  "start_char": 0,
  "end_char": 439,
  "text": "...",
  "document_context": "..."
}
```

Gli offset sono coerenti con il testo salvato:

```python
documento[start_char:end_char] == chunk_text
```

## Benchmark

Il benchmark genera un corpus sintetico e valuta automaticamente tutte le fasi della pipeline in una cartella isolata.

### Test completo

```bash
python run_benchmark.py all \
  --profile smoke \
  --run-name report_smoke_01 \
  --reset
```

Fasi eseguite:

```text
generate → chunk → embed → index → verify → evaluate → tune → rerank
```

Artefatti prodotti:

```text
artifacts/report_smoke_01/
├── data/
├── questions.json
├── generation_manifest.json
├── chunks.jsonl
├── embeddings.jsonl
├── chroma_db/
├── integrity_report.json
├── retrieval_report.json
├── retrieval_config.json
└── reranker_report.json
```

### Profili disponibili

| Profilo | Documenti | Sezioni per documento | Query |
|---|---:|---:|---:|
| `smoke` | 36 | 15 | 84 |
| `standard` | 120 | 60 | 252 |
| `brutal` | 500 | 100 | 1.012 |

Nel profilo `smoke`, le 84 query sono suddivise in:

- 36 query esatte;
- 36 query semantiche;
- 12 query multi-documento.

Con la configurazione verificata vengono prodotti 1.223 chunk.

### Esecuzione per singola fase

```bash
python run_benchmark.py generate --profile smoke --run-name smoke_01 --reset
python run_benchmark.py chunk    --profile smoke --run-name smoke_01
python run_benchmark.py embed    --profile smoke --run-name smoke_01
python run_benchmark.py index    --profile smoke --run-name smoke_01
python run_benchmark.py verify   --profile smoke --run-name smoke_01
python run_benchmark.py evaluate --profile smoke --run-name smoke_01
python run_benchmark.py tune     --profile smoke --run-name smoke_01
python run_benchmark.py rerank   --profile smoke --run-name smoke_01
```

Dopo il primo download dei modelli è possibile aggiungere `--offline`.

## Risultati verificati

Risultati del retriever adattivo sul benchmark sintetico `smoke`:

| Metrica | Valore |
|---|---:|
| Hit@1 | 0,738 |
| Recall@5 | 0,833 |
| MRR | 0,786 |
| MAP | 0,786 |
| nDCG@5 | 0,788 |
| Hit@50 | 0,988 |

Questi risultati indicano che:

- una fonte pertinente compare al primo posto nel 73,8% delle query;
- viene recuperato mediamente l’83,3% delle fonti attese entro i primi cinque risultati;
- almeno una fonte pertinente compare nei primi 50 candidati nel 98,8% dei casi.

> I risultati provengono da dati sintetici e non garantiscono prestazioni equivalenti su documenti reali.

I dettagli completi sono disponibili in:

- [`VERIFICATION.md`](VERIFICATION.md);
- [`benchmark_results/verified_smoke_summary.json`](benchmark_results/verified_smoke_summary.json).

## Metriche disponibili

`evaluate_retrieval.py` calcola:

- Hit@k;
- Precision@k, Recall@k e F1@k;
- Mean Reciprocal Rank;
- Average Precision e MAP;
- nDCG@k;
- risultati separati per categoria;
- latenza media, p50 e p95;
- throughput e tempi end-to-end.

Una fonte rilevante viene contata una sola volta, ma i chunk duplicati continuano a occupare la loro posizione reale. Un risultato al rango 6 non può quindi essere promosso artificialmente entro il cutoff 5.

## Organizzazione del progetto

```text
rag_italiano/
├── data/                    # File TXT di esempio o dell’utente
├── src/                     # Logica interna riutilizzabile
├── tests/                   # 60 test automatici
├── benchmark_results/       # Sintesi dei risultati verificati
├── .github/workflows/       # Test automatici su GitHub
├── main.py                  # Ingestione e chunking
├── embed_chunks.py          # Generazione degli embedding
├── index_chroma.py          # Creazione dell’indice vettoriale
├── ask_adaptive.py          # Comando RAG consigliato
├── run_benchmark.py         # Benchmark completo
├── README.md
├── VERIFICATION.md
├── requirements.txt
└── constraints-tested.txt
```

I file nella radice sono comandi eseguibili. La relativa implementazione è separata nei moduli di `src/`.

## Comandi disponibili

### Uso normale

| File | Funzione |
|---|---|
| `main.py` | Legge e suddivide i documenti |
| `embed_chunks.py` | Crea gli embedding E5 in streaming |
| `index_chroma.py` | Ricrea la collection Chroma/HNSW |
| `ask_adaptive.py` | Esegue retrieval e generazione finale |

### Benchmark e valutazione

| File | Funzione |
|---|---|
| `run_benchmark.py` | Orchestra tutte le fasi |
| `generate_stress_data.py` | Genera corpus e query sintetici |
| `verify_artifacts.py` | Verifica la coerenza degli artefatti |
| `evaluate_retrieval.py` | Calcola le metriche dei retriever |
| `tune_retrieval.py` | Ottimizza i parametri di retrieval |
| `evaluate_reranker.py` | Confronta prima e dopo il reranking |
| `generate_eval_set.py` | Genera domande candidate da revisionare |

### Baseline diagnostiche

| File | Pipeline |
|---|---|
| `search.py` | Solo vector search |
| `search_bm25.py` | Solo BM25 |
| `search_hybrid.py` | Vector + BM25 + RRF |
| `search_adaptive.py` | Routing adattivo |
| `search_tuned.py` | Configurazione prodotta dal tuning |
| `search_reranked.py` | Retrieval configurato + cross-encoder |
| `ask.py` | Vector search + Gemma |
| `ask_hybrid.py` | Hybrid retrieval + Gemma |
| `ask_tuned.py` | Retrieval configurato + Gemma |
| `ask_reranked.py` | Retrieval + reranker + Gemma |

Per l’uso quotidiano è sufficiente ricordare:

```text
main.py → embed_chunks.py → index_chroma.py → ask_adaptive.py
```

## Configurazione

Parametri iniziali del chunking:

```bash
python main.py \
  --input-dir data \
  --output output/chunks.jsonl \
  --chunk-size 700 \
  --chunk-overlap 100 \
  --document-context-chars 1200
```

L’estratto documentale può migliorare il recupero di sezioni profonde, ma aumenta il tempo di embedding.

Può essere disabilitato con:

```bash
python main.py --document-context-chars 0
```

Il valore corretto deve essere misurato sul corpus reale.

## Controlli di integrità

Prima della valutazione vengono confrontati:

- numero e ID dei chunk;
- numero e ID degli embedding;
- fonti annotate nelle query;
- modello e dimensione dei vettori;
- record presenti in ChromaDB;
- impronta SHA-256 del corpus.

La collection viene ricreata durante l’indicizzazione, evitando residui appartenenti a un corpus precedente.

## Visual Studio Code

1. Aprire la cartella del progetto.
2. Aprire la palette dei comandi.
3. Selezionare **Python: Select Interpreter**.
4. Scegliere `.venv/bin/python`.
5. Aprire un nuovo terminale integrato.
6. Eseguire `python check_environment.py`.

## Limiti e sviluppi futuri

La pipeline è verificata, ma non può garantire il 100% di accuratezza su documenti non ancora osservati.

Per una versione professionale saranno necessari, in base al caso d’uso:

1. importazione di PDF, Word e HTML;
2. OCR per scansioni e immagini;
3. estrazione e verifica delle tabelle;
4. chunking basato su titoli, sezioni e paragrafi;
5. metadati di pagina, versione e validità;
6. dataset reale separato per tuning e test;
7. domande non rispondibili e soglie di astensione;
8. valutazione di correttezza, faithfulness e citazioni;
9. autorizzazioni applicate prima del retrieval;
10. logging, audit e monitoraggio delle regressioni.


---

Questo repository dimostra l’intera catena:

```text
documenti → vettori → retrieval → contesto → risposta → citazioni → metriche
```

L’obiettivo non è soltanto produrre una risposta, ma renderne osservabili le fonti, misurare il retrieval e permettere il miglioramento separato di ogni componente.
