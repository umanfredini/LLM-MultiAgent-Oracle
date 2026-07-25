# Multi-Agent Code Review Architecture

> Overview del progetto di tesi per la revisione paritaria, il dibattito controllato e l'arbitraggio del codice basato su LLM (benchmark HumanEval).

---

## 🧭 Project Overview

Questo repository implementa un'architettura multi-agente gerarchica progettata per superare i limiti dei singoli LLM nella generazione e revisione del codice. Il sistema sfrutta una pipeline a strati che combina valutazione indipendente, dialettica controllata tra pari e un arbitro superiore, validando oggettivamente ogni risultato contro una Ground Truth basata su test unitari reali.

---

## ⚙️ Core Pipeline

* **Data Ingestion & Generation**: Estrazione dei problemi da HumanEval e generazione di codice pulito tramite prompt blindati.
* **Round 0 (Independent Jury)**: Valutazione parallela tramite una giuria di LLM (scala 1–5) e calcolo del delta iniziale di disaccordo.
* **Jury Debate**: Cicli di dibattito multi-round per sanare i conflitti e monitorare la convergenza tra gli agenti.
* **Code Auditor**: Arbitrato gerarchico tramite un modello avanzato per sbloccare i task in stallo.
* **Execution Oracle**: Validazione oggettiva e sicura dei test tramite multiprocessing e AST parsing (`PASS`/`FAIL`).

---

## 📊 Key Results

* **Accuratezza Globale**: Raggiunto il **70.1%** di accuratezza complessiva rispetto alla Ground Truth.
* **Consenso Immediato**: Il **68.9%** dei task trova accordo già nella fase di Analisi Individuale (Round 0).
* **Efficacia dell'Auditor**: Gestione e risoluzione efficiente dei task complessi in situazione di stallo strutturale.

---

## 📂 Repository Structure

```text
├── data/                       # Dataset intermedi e Master Dataset (.csv / .json)
├── thesis_plots/               # Grafici analitici ad alta risoluzione per la tesi[cite: 5]
├── 00_data_ingestion.py        # Ingestione HumanEval e generazione codice[cite: 1]
├── 01_blind_judgement.py       # Valutazione Round 0 e calcolo delta[cite: 2]
├── 02_jury_debate.py           # Dibattito multi-round e convergenza[cite: 3]
├── 03_code_auditor.py          # Arbitrato finale per i task in stallo[cite: 4]
├── oracle.py                   # Oracolo di esecuzione sicura e test[cite: 7]
├── generate_dataset.py         # Costruzione del dataset master di tesi[cite: 6]
└── generate_charts.py          # Generazione grafici statistici accademici[cite: 5]
