import json
import os
import re
import requests
from openai import OpenAI

# ==========================================
# CONFIGURAZIONE
# ==========================================
BASE_URL = "http://127.0.0.1:2345/v1"
client = OpenAI(base_url=BASE_URL, api_key="lm-studio")

# Modello pesante per l'arbitrato finale
AUDITOR_MODEL = "gemma-2-27b-it"

# ==========================================
# PROMPT DESIGN (Arbitro del Dibattito)
# ==========================================
SYSTEM_PROMPT = """Sei l'Arbitro Finale (Code Auditor) in un panel di revisione tra agenti LLM.
Il tuo compito NON è ri-valutare il codice da zero, ma agire come arbitro della discussione: devi analizzare le argomentazioni contrapposte della giuria nei vari round, identificare quale giudice ha sollevato critiche fondate e quale ha commesso allucinazioni o bias, emettendo un verdetto finale basato sulla solidità del dibattito tecnico.

Valuta il risultato finale usando la scala da 1 a 5:
1 = Critico, 2 = Insufficiente, 3 = Accettabile, 4 = Buono, 5 = Eccellente.

Rispondi SEMPRE e SOLO con un oggetto JSON valido strutturato ESATTAMENTE così:
{
    "mappa_disaccordo": "Sintetizza il nucleo del conflitto argomentativo tra i giudici.",
    "risoluzione_critica": "Analizza le argomentazioni della giuria: spiega quale tesi è tecnicamente fondata e perché.",
    "verdetto_finale": <numero intero da 1 a 5>
}
"""


def carica_modello(model_name):
  print(f"\n[SISTEMA] Richiesta caricamento Code Auditor: {model_name} ...")
  url = f"{BASE_URL}/models"
  try:
    response = requests.post(url, json={"model": model_name})
    if response.status_code == 200:
      print(f"[SISTEMA] Modello {model_name} caricato in VRAM!")
    else:
      print(
          f"[ATTENZIONE] HTTP {response.status_code}. Controlla l'API Identifier"
          " su LM Studio."
      )
  except Exception as e:
    print(f"[ERRORE] LM Studio non raggiungibile: {e}")


def pulisci_json_llm(testo_grezzo):
  try:
    match = re.search(r"\{.*\}", testo_grezzo, re.DOTALL)
    if match:
      return json.loads(match.group(0))
    return json.loads(testo_grezzo)
  except Exception:
    return {
        "mappa_disaccordo": "Errore",
        "risoluzione_critica": "Errore parsing",
        "verdetto_finale": 2,  # Fallback a 2 (insufficienza conservativa)
    }


def formatta_storia_dibattito(storia_json):
  """Trasforma la cronologia dei round in un formato testuale leggibile per l'Auditor."""
  testo = ""
  for round_num, giudici_data in storia_json.items():
    testo += f"\n--- ROUND {round_num} ---\n"
    for giudice, dati in giudici_data.items():
      voto = dati.get("voto", "N/A")
      analisi = dati.get("analisi", "N/A")
      testo += f"[{giudice}]: Voto {voto} - Analisi: {analisi}\n"
  return testo


def run_auditor():
  print("=" * 60)
  print("AVVIO FASE 5: ARBITRATO FINALE (CODE AUDITOR)")
  print("=" * 60)

  input_file = os.path.join("data", "02_tasks_for_auditor.json")
  if not os.path.exists(input_file):
    print(f"[INFO] File {input_file} non trovato. Nessun conflitto da risolvere.")
    return

  with open(input_file, "r", encoding="utf-8") as f:
    tasks_conflitto = json.load(f)

  if not tasks_conflitto:
    print("[INFO] Nessun task richiede l'intervento dell'Auditor.")
    return

  risultati_auditor = []

  # Caricamento del Modello Pesante
  carica_modello(AUDITOR_MODEL)

  for item in tasks_conflitto:
    task_id = item["task_id"]
    dati_task = item["dati_originali"]
    storia = item["storia_dibattito"]

    print(f"\n-> Analisi del conflitto per {task_id} ...")

    cronologia_testuale = formatta_storia_dibattito(storia)

    user_content = (
        f"CRONOLOGIA DEL DIBATTITO DELLA GIURIA (IN STALLO):\n"
        f"{cronologia_testuale}\n\n"
        f"CODICE OGGETTO DELLA DISCUSSIONE:\n{dati_task['candidate_solution']}\n\n"
        f"PROBLEMA:\n{dati_task['prompt']}\n\n"
        "Istruzione: Valuta il confronto tra i giudici. Chi ha argomentato"
        " meglio? Quali critiche erano reali e quali infondate? Emetti il"
        " verdetto finale sulla base della discussione."
    )

    try:
      response = client.chat.completions.create(
          model=AUDITOR_MODEL,
          messages=[
              {"role": "system", "content": SYSTEM_PROMPT},
              {"role": "user", "content": user_content},
          ],
          temperature=0.0,
      )
      dati_json = pulisci_json_llm(response.choices[0].message.content)
    except Exception as e:
      print(f"  [!] Errore API Auditor: {e}")
      dati_json = {
          "mappa_disaccordo": f"Errore {e}",
          "risoluzione_critica": "Fallimento",
          "verdetto_finale": 2,
      }

    voto_auditor = int(dati_json.get("verdetto_finale", 2))
    print(f"  -> Verdetto Finale Auditor (Voto: {voto_auditor})")

    # Assemblaggio del record per l'Oracolo (manteniamo dati_originali e inseriamo il giudizio)
    risultati_auditor.append({
        "task_id": task_id,
        "motivo_auditor": item.get("motivo_auditor", "sconosciuto"),
        "dati_originali": dati_task,
        "storia_dibattito": storia,
        "valutazione_auditor": dati_json,
    })

  output_file = os.path.join("data", "03_auditor_verdicts.json")
  with open(output_file, "w", encoding="utf-8") as f:
    json.dump(risultati_auditor, f, indent=4)

  print(f"\n[SUCCESSO] Arbitrato concluso. Risultati salvati in {output_file}.")


if __name__ == "__main__":
  run_auditor()