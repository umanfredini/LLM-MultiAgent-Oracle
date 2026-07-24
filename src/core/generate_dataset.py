import json
import os
import pandas as pd
from oracle import CodeOracle, get_votes_safely


def get_error_category(giuria_verdict, ground_truth):
    """Categorizza l'esito per l'analisi statistica della tesi."""
    if giuria_verdict == "PASS" and ground_truth == "PASS":
        return "True_Positive"
    elif giuria_verdict == "FAIL" and ground_truth == "FAIL":
        return "True_Negative"
    elif giuria_verdict == "PASS" and ground_truth == "FAIL":
        return "False_Positive"  # Rischio: promesso codice rotto
    elif giuria_verdict == "FAIL" and ground_truth == "PASS":
        return "False_Negative"  # Bias conservativo: bocciato codice valido
    return "Unknown"


def build_master_dataset():
    # Inizializzazione corretta dell'Oracolo (senza errori di battitura)
    oracle = CodeOracle()

    # Fonti dei dati suddivise per stadio della pipeline
    sources = [
        ("data/01_tasks_resolved.json", "Round_0"),
        ("data/02_tasks_resolved_post_debate.json", "Post_Debate"),
        ("data/03_auditor_verdicts.json", "Auditor")
    ]

    master_records = []

    print("Generazione del dataset Master per la tesi...")
    print(f"{'TASK ID':<20} | {'STADIO':<15} | {'GIURIA':<6} | {'REALTÀ':<6} | {'CATEGORIA'}")
    print("-" * 65)

    for f_path, stage in sources:
        if not os.path.exists(f_path):
            print(f"[ATTENZIONE] File non trovato: {f_path}. Saltato.")
            continue

        with open(f_path, "r", encoding="utf-8") as f:
            try:
                tasks = json.load(f)
            except Exception as e:
                print(f"[ERRORE] Impossibile leggere {f_path}: {e}")
                continue

        for item in tasks:
            task_id = item["task_id"]

            # Gestione dati originali a seconda della struttura del JSON
            if "dati_originali" in item:
                dati = item["dati_originali"]
            else:
                dati = item

            delta_iniziale = item.get("delta_iniziale", 0)

            # Estrazione sicura dei voti
            voti = get_votes_safely(item)
            if not voti and "valutazione_auditor" in item:
                voto_auditor = item["valutazione_auditor"].get("verdetto_finale", 2)
                voti = [voto_auditor]

            voto_medio = round(sum(voti) / len(voti), 2) if voti else 0.0

            # Calcolo dei round di dibattito impiegati
            storia = item.get("storia_dibattito", {})
            round_impiegati = len(storia) - 1 if storia else 0
            if round_impiegati < 0:
                round_impiegati = 0

            giuria_verdict = "PASS" if voto_medio >= 3 else "FAIL"

            # Verifica oggettiva con l'Oracolo
            candidate_code = dati.get("candidate_solution", "")
            test_suite = dati.get("test_suite", "")
            realtà_pass = oracle.evaluate(candidate_code, test_suite)
            ground_truth = "PASS" if realtà_pass else "FAIL"

            is_accurate = (giuria_verdict == ground_truth)
            categoria = get_error_category(giuria_verdict, ground_truth)

            print(f"{task_id:<20} | {stage:<15} | {giuria_verdict:<6} | {ground_truth:<6} | {categoria}")

            master_records.append({
                "task_id": task_id,
                "stadio_risoluzione": stage,
                "delta_iniziale": delta_iniziale,
                "round_impiegati": round_impiegati,
                "voto_medio": voto_medio,
                "giuria_verdict": giuria_verdict,
                "ground_truth": ground_truth,
                "is_accurate": is_accurate,
                "categoria_errore": categoria
            })

    os.makedirs("data", exist_ok=True)

    # Salvataggio in JSON
    json_output = "data/thesis_master_dataset.json"
    with open(json_output, "w", encoding="utf-8") as f:
        json.dump(master_records, f, indent=4)

    # Salvataggio in CSV (ideale per Pandas / Grafici)
    df = pd.DataFrame(master_records)
    csv_output = "data/thesis_master_dataset.csv"
    df.to_csv(csv_output, index=False)

    print("-" * 65)
    print(f"[SUCCESSO] Dataset Master creato con successo!")
    print(f" - JSON salvato in: {json_output}")
    print(f" - CSV salvato in: {csv_output}")


if __name__ == "__main__":
    build_master_dataset()