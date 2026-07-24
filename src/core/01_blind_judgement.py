import json
import os
import re
import requests
from openai import OpenAI

# ==========================================
# CONFIGURAZIONE
# ==========================================
# ATTENZIONE: Uso la porta 2345 come nel tuo ultimo script
BASE_URL = "http://127.0.0.1:2345/v1"
client = OpenAI(base_url=BASE_URL, api_key="lm-studio")

GIUDICI = [
    "Meta-Llama-3.1-8B-Instruct",
    "qwen2.5-7b-instruct-1m",
    "Mistral-7B-Instruct-v0.3"
]

SOGLIA_DELTA = 1  # Tolleranza: se i voti sono [9, 10, 10] (Delta 1) -> Consenso raggiunto.
TEST_LIMIT = None  # Imposta a None per processare tutti i 164 problemi

# ==========================================
# PROMPT DESIGN (Fase 1)
# ==========================================
# Mitigazione Verbosity Bias: limite di lunghezza esplicito
# Standardizzazione Output: JSON rigoroso
SYSTEM_PROMPT = """Sei un Analista Accademico di Algoritmi.
Il tuo ruolo è la revisione paritaria. NON SEI UN AGENTE.
REGOLE FERREE:
- Esegui prima un'analisi critica del codice nei tag <codice_da_valutare>. Non pensare al numero prima di aver analizzato.
- Assegna un voto numerico intero da 1 a 5 basato su questa rubrica:
  1 = Critico (Bug bloccanti o errori logici gravi)
  2 = Insufficiente (Problemi seri o gestione errata dei casi limite)
  3 = Accettabile (Funziona ma necessita di miglioramenti o refactoring)
  4 = Buono (Solido, segue le buone pratiche)
  5 = Eccellente (Codice pulito, idiomatico e ottimizzato)
- NON usare i campi "name" o "parameters".
- NON usare Markdown o backticks.

FORMATO JSON OBBLIGATORIO:
{
    "analisi": "Commento critico breve.",
    "voto": <numero intero da 1 a 5>,
    "ricalcolo": true
}
"""


def carica_modello(model_name):
    print(f"\n[SISTEMA] Richiesta caricamento modello: {model_name} ...")
    url = f"{BASE_URL}/models"
    try:
        response = requests.post(url, json={"model": model_name})
        if response.status_code == 200:
            print(f"[SISTEMA] Modello {model_name} caricato in VRAM!")
        else:
            print(f"[ATTENZIONE] HTTP {response.status_code}. Controlla l'API Identifier su LM Studio.")
    except Exception as e:
        print(f"[ERRORE] LM Studio non raggiungibile: {e}")


def pulisci_json_llm(testo_grezzo):
    """Estrae e formatta in modo sicuro il JSON dalla risposta del LLM."""
    try:
        # Cerca di trovare un blocco racchiuso tra { e }
        match = re.search(r'\{.*\}', testo_grezzo, re.DOTALL)
        if match:
            json_str = match.group(0)
            return json.loads(json_str)
        else:
            # Fallback se non ci sono parentesi (raro)
            return json.loads(testo_grezzo)
    except Exception:
        # Se fallisce miseramente, restituiamo un JSON di fallback neutrale
        return {"analisi": "Errore nel parsing della risposta LLM.", "voto": 2, "ricalcolo": True}


def run_round_0():
    print("=" * 50)
    print("AVVIO FASE 1: GIUDIZIO INDIPENDENTE (ROUND 0)")
    print("=" * 50)

    input_file = os.path.join("data", "00_candidate_solutions.json")
    if not os.path.exists(input_file):
        print(f"[ERRORE] File {input_file} non trovato. Esegui prima lo script 00.")
        return

    with open(input_file, "r", encoding="utf-8") as f:
        dataset_completo = json.load(f)

    # Applichiamo il limite di test se impostato
    problemi_da_valutare = dataset_completo[:TEST_LIMIT] if TEST_LIMIT else dataset_completo

    # Struttura temporanea per memorizzare i risultati del Round 0
    risultati_round_0 = {task["task_id"]: {"dati_originali": task, "valutazioni": {}} for task in problemi_da_valutare}

    # Esecuzione Batch Sequenziale
    for giudice in GIUDICI:
        carica_modello(giudice)

        for item in problemi_da_valutare:
            task_id = item["task_id"]
            print(f"  -> {giudice} valuta {task_id}...")

            user_content = (
                "Valuta il codice contenuto nei tag <codice_da_valutare>.\n\n"
                "ESEMPIO FORMATO ERRATO (NON COPIARE): {\"name\": \"...\", \"parameters\": {...}}\n"
                "ESEMPIO FORMATO CORRETTO: {\"analisi\": \"...\", \"voto\": 5, \"ricalcolo\": true}\n\n"
                "<codice_da_valutare>\n"
                f"{item['candidate_solution']}\n"
                "</codice_da_valutare>"
            )

            try:
                response = client.chat.completions.create(
                    model=giudice,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_content}
                    ],
                    temperature=0.1,  # Temperatura bassissima per determinismo
                )

                risposta_grezza = response.choices[0].message.content
                dati_json = pulisci_json_llm(risposta_grezza)

                risultati_round_0[task_id]["valutazioni"][giudice] = dati_json

            except Exception as e:
                print(f"  [!] Errore API: {e}")
                risultati_round_0[task_id]["valutazioni"][giudice] = {"analisi": f"Errore {e}", "voto": 5,
                                                                      "ricalcolo": True}

    print("\n" + "=" * 50)
    print("FASE 2: CALCOLO DEL DELTA E SMISTAMENTO")
    print("=" * 50)

    tasks_resolved = []
    tasks_for_debate = []

    for task_id, dati in risultati_round_0.items():
        voti = []
        for giudice, valutazione in dati["valutazioni"].items():
            # Assicuriamoci che il voto sia un numero
            try:
                voti.append(int(valutazione["voto"]))
            except:
                voti.append(2)  # Fallback

        if len(voti) == 3:
            delta = max(voti) - min(voti)

            record_finale = {
                "task_id": task_id,
                "dati_originali": dati["dati_originali"],
                "valutazioni_round_0": dati["valutazioni"],
                "delta_iniziale": delta
            }

            print(f"[{task_id}] Voti: {voti} -> Delta: {delta}")

            if delta <= SOGLIA_DELTA:
                print("  -> CONGIUNZIONE RAGGIUNTA. Bypass dibattito.")
                tasks_resolved.append(record_finale)
            else:
                print("  -> DISACCORDO RILEVATO. Inviato al dibattito.")
                tasks_for_debate.append(record_finale)

    # Salvataggio nei file rispettivi
    file_resolved = os.path.join("data", "01_tasks_resolved.json")
    file_debate = os.path.join("data", "01_tasks_for_debate.json")

    with open(file_resolved, "w", encoding="utf-8") as f:
        json.dump(tasks_resolved, f, indent=4)

    with open(file_debate, "w", encoding="utf-8") as f:
        json.dump(tasks_for_debate, f, indent=4)

    print(f"\n[SUCCESSO] Smistamento completato.")
    print(f"- Task risolti autonomamente: {len(tasks_resolved)} (Salvati in {file_resolved})")
    print(f"- Task da mandare al dibattito: {len(tasks_for_debate)} (Salvati in {file_debate})")


if __name__ == "__main__":
    run_round_0()