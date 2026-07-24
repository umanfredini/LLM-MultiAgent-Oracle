import json
import os
import re
import requests
import random
from openai import OpenAI
import copy

# ==========================================
# CONFIGURAZIONE
# ==========================================
BASE_URL = "http://127.0.0.1:2345/v1"
client = OpenAI(base_url=BASE_URL, api_key="lm-studio")

GIUDICI = [
    "Meta-Llama-3.1-8B-Instruct",
    "qwen2.5-7b-instruct-1m",
    "Mistral-7B-Instruct-v0.3"
]

MAX_ROUNDS = 3
SOGLIA_DELTA = 1

# ==========================================
# PROMPT DESIGN (Mitigazione Bias)
# ==========================================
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
    "ricalcolo": true se il voto e l'analisi differiscono dal tuo round precedente, false altrimenti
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
            print(f"[ATTENZIONE] HTTP {response.status_code}.")
    except Exception as e:
        print(f"[ERRORE] LM Studio non raggiungibile: {e}")


def pulisci_json_llm(testo_grezzo):
    try:
        match = re.search(r'\{.*\}', testo_grezzo, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        return json.loads(testo_grezzo)
    except Exception:
        return {"analisi": "Errore parsing.", "voto": 5, "ricalcolo": False}


def run_debate():
    print("=" * 60)
    print("AVVIO FASE 3: DIBATTITO ATTIVO E RIANALISI")
    print("=" * 60)

    input_file = os.path.join("data", "01_tasks_for_debate.json")
    if not os.path.exists(input_file):
        print(f"[ERRORE] File {input_file} non trovato. Nessun problema da dibattere?")
        return

    with open(input_file, "r", encoding="utf-8") as f:
        tasks_attivi = json.load(f)

    if not tasks_attivi:
        print("Nessun task necessita di dibattito. Uscita.")
        return

    # Liste per smistare i task alla fine del processo
    tasks_resolved_post_debate = []
    tasks_for_auditor = []

    # Struttura per memorizzare la history dei round
    # task_history[task_id][round_num] = {giudice: valutazione_json}
    task_history = {}
    for t in tasks_attivi:
        task_history[t["task_id"]] = {0: t["valutazioni_round_0"]}

    for round_corrente in range(1, MAX_ROUNDS + 1):
        if not tasks_attivi:
            print("\n[INFO] Tutti i task sono stati risolti o mandati all'Auditor. Dibattito concluso in anticipo!")
            break

        print(f"\n" + "=" * 40)
        print(f" ROUND DI DIBATTITO {round_corrente}")
        print("=" * 40)

        # Inizializziamo il dizionario per il round corrente
        for t in tasks_attivi:
            task_history[t["task_id"]][round_corrente] = {}

        # 1. Fase di Iniezione Modelli (Esecuzione Sequenziale a Blocchi)
        for giudice_in_esame in GIUDICI:
            carica_modello(giudice_in_esame)

            for item in tasks_attivi:
                task_id = item["task_id"]
                dati_task = item["dati_originali"]
                print(f"  -> {giudice_in_esame} sta rivalutando {task_id}...")

                voti_precedenti = task_history[task_id][round_corrente - 1]
                voto_mio = voti_precedenti.get(giudice_in_esame, {})

                # Mitigazione Positional Bias: Estraiamo le opinioni altrui e le mescoliamo
                opinioni_altri = []
                for altro_giudice, val_altro in voti_precedenti.items():
                    if altro_giudice != giudice_in_esame:
                        opinioni_altri.append(
                            f"- Giudice anonimo: Voto {val_altro.get('voto')}. Analisi: {val_altro.get('analisi')}")
                random.shuffle(opinioni_altri)
                opinioni_formattate = "\n".join(opinioni_altri)

                # Mitigazione Self-Enhancement Bias: Ordine gerarchico rovesciato
                user_content = (
                    "Analizza i dati nei tag seguenti e fornisci un verdetto JSON.\n\n"
                    "<problema>\n{dati_task['prompt']}\n</problema>\n\n"
                    "<soluzione>\n{dati_task['candidate_solution']}\n</soluzione>\n\n"
                    "<opinioni_colleghi>\n{opinioni_formattate}\n</opinioni_colleghi>\n\n"
                    "<tua_valutazione_precedente>\n"
                    f"Voto: {voto_mio.get('voto')}\n"
                    f"Analisi: {voto_mio.get('analisi')}\n"
                    "</tua_valutazione_precedente>"
                )

                try:
                    response = client.chat.completions.create(
                        model=giudice_in_esame,
                        messages=[
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": user_content}
                        ],
                        temperature=0.1,
                    )
                    dati_json = pulisci_json_llm(response.choices[0].message.content)
                    task_history[task_id][round_corrente][giudice_in_esame] = dati_json
                except Exception as e:
                    print(f"  [!] Errore API: {e}")
                    task_history[task_id][round_corrente][giudice_in_esame] = {"analisi": f"Errore {e}", "voto": 2,
                                                                               "ricalcolo": False}

        # 2. Fase 4: Valutazione dello Stato di Convergenza (Fine Round)
        tasks_rimanenti = []
        for item in tasks_attivi:
            task_id = item["task_id"]
            valutazioni_nuove = task_history[task_id][round_corrente]
            valutazioni_vecchie = task_history[task_id][round_corrente - 1]

            voti_numerici = [int(v.get('voto', 5)) for v in valutazioni_nuove.values()]
            delta_attuale = max(voti_numerici) - min(voti_numerici)

            # Controllo 1: Consenso Perfetto Spontaneo
            if delta_attuale <= SOGLIA_DELTA:
                print(f"[{task_id}] -> Consenso Raggiunto (Delta: {delta_attuale}). Spostato in Resolved.")
                item["storia_dibattito"] = task_history[task_id]
                tasks_resolved_post_debate.append(item)
                continue  # Esce dal dibattito

            # Controllo 2: Stagnazione Informativa
            stagnazione = True
            for g in GIUDICI:
                voto_vecchio = valutazioni_vecchie.get(g, {}).get("voto")
                voto_nuovo = valutazioni_nuove.get(g, {}).get("voto")
                ricalcolo = valutazioni_nuove.get(g, {}).get("ricalcolo", True)

                # Se anche solo un giudice ha cambiato voto o ha detto "ricalcolo: true", NON c'è stagnazione
                if voto_vecchio != voto_nuovo or ricalcolo is True:
                    stagnazione = False
                    break

            if stagnazione:
                print(f"[{task_id}] -> Stagnazione Informativa rilevata. Nessuno cede. Spostato all'Auditor.")
                item["storia_dibattito"] = task_history[task_id]
                item["motivo_auditor"] = "stagnazione"
                tasks_for_auditor.append(item)
                continue  # Esce dal dibattito

            # Se siamo qui, il dibattito è ancora vivo. Lo teniamo per il round successivo (se c'è)
            tasks_rimanenti.append(item)

        # Aggiorniamo la lista dei task attivi per il prossimo round
        tasks_attivi = tasks_rimanenti

    # 3. Pulizia di fine ciclo (se abbiamo raggiunto MAX_ROUNDS e ci sono ancora task attivi)
    for item in tasks_attivi:
        print(f"[{item['task_id']}] -> Max Round raggiunti senza consenso. Spostato all'Auditor.")
        item["storia_dibattito"] = task_history[item["task_id"]]
        item["motivo_auditor"] = "max_rounds"
        tasks_for_auditor.append(item)

    # Salvataggio
    os.makedirs("data", exist_ok=True)
    file_resolved = os.path.join("data", "02_tasks_resolved_post_debate.json")
    file_auditor = os.path.join("data", "02_tasks_for_auditor.json")

    with open(file_resolved, "w", encoding="utf-8") as f:
        json.dump(tasks_resolved_post_debate, f, indent=4)

    with open(file_auditor, "w", encoding="utf-8") as f:
        json.dump(tasks_for_auditor, f, indent=4)

    print(f"\n[SUCCESSO] Dibattito concluso.")
    print(f"- Task risolti dopo il dibattito: {len(tasks_resolved_post_debate)}")
    print(f"- Task inviati all'Auditor per conflitto: {len(tasks_for_auditor)}")


if __name__ == "__main__":
    run_debate()