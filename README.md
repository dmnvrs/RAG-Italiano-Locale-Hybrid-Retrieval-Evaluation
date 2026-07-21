# RAG italiano locale — versione verificata

Prototipo generico, modulare e commentato per interrogare documenti TXT in
italiano. L'intera pipeline viene eseguita localmente e dispone di retrieval
vettoriale, ricerca lessicale, fusione delle classifiche, reranking opzionale e
generazione con un LLM.

Il corpus finanziario prodotto dal generatore è esclusivamente un dataset
sintetico di test. Il software RAG non è legato a un settore specifico.

## Pipeline reale

```text
TXT UTF-8
  → Unicode NFC
  → chunk con overlap, fonte, offset e contesto del documento
  → router della domanda
      ├→ domanda descrittiva → multilingual-e5-base → ChromaDB / HNSW
      └→ domanda con codice  → HNSW + BM25 → Weighted RRF + exact-match boost
                                                        ↓
                                      cross-encoder opzionale, solo se validato
                                                        ↓
                                                   top-k chunk
                                                        ↓
                                           Gemma 3 tramite Ollama
                                                        ↓
                                             risposta con citazioni
```

- **multilingual-e5-base** trasforma domanda e chunk in vettori da 768
  dimensioni. Usa correttamente i prefissi `query:` e `passage:`. La revisione
  predefinita del modello è bloccata al commit verificato.
- **Contestualizzazione tramite estratto iniziale** concatena un breve estratto
  del documento al chunk prima dell'encoding. Il vettore rappresenta quindi
  testo locale e contesto documentale; il testo originale resta intatto per
  risposta e citazioni.
- **ChromaDB/HNSW** recupera rapidamente i vettori semanticamente vicini.
- **BM25** trova sigle, codici, numeri e parole esatte.
- **Router** riconosce le domande con identificativi. La baseline verificata usa
  HNSW + BM25 + Weighted RRF per tali domande e il solo ramo vettoriale per le
  domande descrittive. Queste regole sono configurazioni iniziali, non pesi
  universali: vanno rivalutate sui documenti reali annotati.
- **RRF** combina le posizioni delle due classifiche quando entrambi i rami sono
  attivi, senza sommare punteggi nativi incompatibili.
- **Cross-encoder** può leggere congiuntamente domanda e ciascun candidato e
  riordinarli. Non viene attivato per impostazione predefinita: va mantenuto
  soltanto se migliora un test separato. Anche la revisione predefinita è
  bloccata al commit verificato.
- **Ollama/Gemma 3** è istruito a generare la risposta finale usando soltanto il
  contesto recuperato. La faithfulness deve comunque essere misurata: un prompt
  non costituisce una garanzia matematica.

## Installazione pulita da zero

È raccomandato Python 3.11. Non usare l'ambiente globale Anaconda.

```bash
cd /percorso/della/cartella/rag_italiano
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt -c constraints-tested.txt
python check_environment.py
python -m unittest discover -s tests -v
```

`check_environment.py` deve confermare la `.venv` e tutti gli import. Se il
comando `python3.11` non esiste, installare prima Python 3.11 con il metodo
previsto dal proprio sistema operativo.

In Visual Studio Code:

1. aprire la cartella del progetto;
2. aprire la palette dei comandi;
3. scegliere **Python: Select Interpreter**;
4. selezionare `.venv/bin/python`;
5. aprire un nuovo terminale integrato e rieseguire `python check_environment.py`.

Per la generazione:

1. installare separatamente l'applicazione Ollama per il proprio sistema;
2. in un secondo terminale, avviare il servizio e scaricare Gemma 3:

```bash
ollama serve
ollama pull gemma3:4b
```

Il pacchetto Python `ollama` incluso in `requirements.txt` è soltanto il client:
non installa il programma Ollama né il modello Gemma. Su macOS l'applicazione
Ollama può avere già avviato il servizio; in tal caso `ollama serve` non è
necessario. E5 e il cross-encoder vengono scaricati alla prima esecuzione e poi
letti dalla cache locale.

## Uso sui propri file TXT

Inserire i documenti UTF-8 dentro `data/`, anche in sottocartelle. Poi eseguire
un comando alla volta:

```bash
python main.py
python embed_chunks.py
python index_chroma.py
python search_adaptive.py "Scrivere qui una domanda"
python ask_adaptive.py "Scrivere qui una domanda" --show-context
```

Il reranker si abilita con `--rerank` soltanto dopo che
`evaluate_reranker.py` ne ha dimostrato il beneficio sul proprio test set:

```bash
python ask_adaptive.py "Scrivere qui una domanda" --rerank --show-context
```

I file prodotti sono:

```text
data/*.txt
  → output/chunks.jsonl
  → output/embeddings.jsonl
  → chroma_db/
```

`index_chroma.py` ricrea sempre la collection: non può lasciare record vecchi
appartenenti a un corpus precedente. Le ricerche ibride controllano inoltre
conteggio, modello e impronta del corpus prima di partire.

Parametri iniziali modificabili:

```bash
python main.py \
  --input-dir data \
  --output output/chunks.jsonl \
  --chunk-size 700 \
  --chunk-overlap 100 \
  --document-context-chars 1200
```

L'estratto documentale può migliorare il recupero di sezioni profonde, come nel
benchmark sintetico verificato, ma aumenta il tempo necessario per generare gli
embedding. Può essere ridotto o disabilitato con
`--document-context-chars 0`; il valore corretto va misurato sui documenti
reali.

## Benchmark isolato e riproducibile

Ogni prova usa una cartella indipendente:

```text
artifacts/<nome_prova>/
```

Questo impedisce di valutare, per esempio, domande `brutal` contro un indice
`standard`. Il controllo obbligatorio confronta:

- ID e numero dei chunk;
- ID e numero degli embedding;
- fonti citate dalle domande;
- modello e dimensione dei vettori;
- record presenti in ChromaDB;
- impronta SHA-256 del corpus.

### Prova completa in un comando

```bash
python run_benchmark.py all \
  --profile smoke \
  --run-name smoke_01 \
  --reset
```

### Stessa prova, una fase alla volta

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

Dopo che i modelli sono nella cache, si può aggiungere `--offline` a ogni
comando per impedire qualsiasi download.

| Profilo | Documenti | Sezioni/documento | Domande |
|---|---:|---:|---:|
| `smoke` | 36 | 15 | 84 |
| `standard` | 120 | 60 | 252 |
| `brutal` | 500 | 100 | 1.012 |

Esempio brutale:

```bash
python run_benchmark.py all \
  --profile brutal \
  --run-name brutal_01 \
  --candidate-k 100 \
  --reset
```

Il profilo `brutal` può superare centomila chunk, produrre diversi gigabyte di
artefatti e richiedere ore su CPU. Embedding e indicizzazione sono eseguiti in
streaming per non materializzare tutti i vettori in RAM; BM25 deve comunque
caricare il testo dei chunk, mentre il reranker valuta molte coppie
domanda–passaggio ed è la fase più lenta.

## Metriche disponibili

`evaluate_retrieval.py` calcola per vector, BM25, RRF e routing adattivo:

- Hit@k;
- Precision@k, Recall@k e F1@k;
- MRR;
- Average Precision e MAP al cutoff dei candidati;
- nDCG@k;
- risultati per categoria;
- latenza media, p50, p95 e throughput;
- tempi delle singole componenti e tempi end-to-end.

Le metriche documentali contano una fonte rilevante una sola volta, ma i chunk
duplicati continuano a occupare la loro posizione reale: un risultato al rango
6 non viene promosso artificialmente entro il cutoff 5.
`evaluate_reranker.py` confronta invece la classifica prima e dopo il
cross-encoder, contando miglioramenti e peggioramenti di rango.

Il tuning seleziona automaticamente pesi e parametri RRF su domande annotate.
Non addestra E5, il cross-encoder o Gemma: è ottimizzazione degli
iperparametri di retrieval. Con i documenti reali richiede quindi un dataset di
domande con fonti attese; dai soli TXT non è possibile sapere automaticamente
quale risposta sia corretta.

Nel comando `run_benchmark.py all`, tuning e valutazione del reranker sono due
esperimenti distinti: il tuning salva `retrieval_config.json`, mentre il report
del reranker misura la strategia adattiva indicata sopra. Per valutare
esplicitamente il reranker sulla configurazione appresa si può eseguire:

```bash
python evaluate_reranker.py \
  --retriever tuned \
  --questions artifacts/smoke_01/questions.json \
  --chunks artifacts/smoke_01/chunks.jsonl \
  --database artifacts/smoke_01/chroma_db \
  --collection rag_smoke_01 \
  --config artifacts/smoke_01/retrieval_config.json \
  --allow-unreviewed \
  --output artifacts/smoke_01/reranker_tuned_report.json
```

## Organizzazione dei file

File essenziali per l'uso normale:

- `main.py`: caricamento e chunking;
- `embed_chunks.py`: embedding E5 in streaming;
- `index_chroma.py`: indice HNSW pulito;
- `ask_adaptive.py`: pipeline finale, con `--rerank` opzionale;
- `src/`: implementazione modulare riutilizzabile.

File per test e ricerca sperimentale:

- `run_benchmark.py`: orchestration isolata del benchmark;
- `verify_artifacts.py`: controllo di integrità;
- `evaluate_retrieval.py`: tutte le metriche dei retriever;
- `tune_retrieval.py`: tuning senza sovrapposizione di fonti;
- `evaluate_reranker.py`: valutazione del cross-encoder;
- `search_*.py` e `ask_*.py`: baseline utili per confrontare le singole fasi;
- `tests/`: test deterministici senza download di modelli.

I file nella radice sono comandi; `src/` contiene la logica. Questa separazione
mantiene il codice testabile senza trasformarlo in un unico file monolitico.

Prima di rendere pubblico il repository, scegliere consapevolmente una licenza
(per esempio MIT, Apache-2.0 oppure una licenza proprietaria). Il pacchetto non
ne impone una automaticamente, perché la scelta determina i diritti concessi a
terzi.

## Limiti e passaggio a documenti reali

Il software è stato verificato, ma nessun RAG può garantire il 100% di
accuratezza su documenti non ancora osservati. Il benchmark sintetico dimostra
coerenza della pipeline e consente confronti riproducibili; non sostituisce un
test set umano sul dominio reale.

Per una versione finale saranno necessari, in base al progetto:

1. conversione di PDF, Word e HTML in testo strutturato;
2. OCR per scansioni e immagini;
3. estrazione e verifica di tabelle;
4. metadati di pagina, sezione, versione e validità;
5. dataset reale separato per tuning e test finale;
6. domande non rispondibili e soglie di astensione;
7. valutazione di correttezza, faithfulness e citazioni della risposta;
8. autorizzazioni prima del retrieval, logging e audit;
9. monitoraggio di latenza, RAM, spazio e regressioni nel tempo.
