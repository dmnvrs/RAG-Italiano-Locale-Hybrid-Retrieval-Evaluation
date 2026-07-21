# Verifica della versione consegnata

Data della verifica: 21 luglio 2026.

## Ambiente realmente eseguito

- macOS, Python 3.11.5 in `.venv`;
- NumPy 1.26.4;
- sentence-transformers 5.6.0;
- Transformers 5.14.1;
- PyTorch 2.13.0;
- ChromaDB 1.5.9;
- client Ollama 0.6.2;
- protobuf 7.35.1.

`check_environment.py` ha importato correttamente tutte le dipendenze. Le
stesse versioni sono bloccate in `constraints-tested.txt`.

## Controlli automatici

- compilazione di tutti i file Python: superata;
- 60 test unitari deterministici: superati;
- controllo artefatti end-to-end: superato;
- generazione locale con `gemma3:4b`: eseguita con risposta e citazione.

Il controllo end-to-end ha confrontato 84 domande, 1.223 chunk, 1.223
embedding, 1.223 record Chroma, 36 fonti, modello E5 e dimensione 768. Impronta
del corpus verificato:

```text
2ca8b75b14596e7a56b3b0c402c865e104d65516c9b48b761e8e1dcc3467b6e4
```

## Benchmark sintetico verificato

Il corpus smoke comprende 36 documenti sintetici, 15 sezioni per documento e
84 domande (36 exact, 36 semantic, 12 multi-document). Con `candidate_k=50`, la
strategia adattiva ha ottenuto:

| Metrica | Valore |
|---|---:|
| Hit@1 | 0,738 |
| Recall@5 | 0,833 |
| MRR | 0,786 |
| MAP | 0,786 |
| nDCG@5 | 0,788 |

Sulle sole domande semantiche, la ricerca vettoriale ha ottenuto Recall@5
0,611. Questi numeri misurano un dataset sintetico e non anticipano le
prestazioni sui documenti dell'utente.

## Decisione sul reranker

Il cross-encoder provato non è attivo per impostazione predefinita. Sul test
verificato ha ridotto Recall@5 da 0,833 a 0,813, MRR da 0,786 a 0,728 e
nDCG@5 da 0,788 a 0,730. Il codice resta disponibile per confrontare altri
modelli, ma deve essere abilitato soltanto dopo un miglioramento misurato su un
test set separato.

## Limite della verifica

Non è corretto promettere accuratezza del 100% su documenti non ancora
osservati. Questa verifica dimostra che software, formati, indice, retrieval,
metriche e generazione funzionano insieme. Accuratezza, astensione,
faithfulness e citazioni dovranno essere misurate su domande annotate ricavate
dal corpus reale.
