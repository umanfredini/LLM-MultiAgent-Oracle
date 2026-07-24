import json
import os
import multiprocessing
import ast
import sys
import io


def _run_test(codice_completo, q):
    try:
        ast.parse(codice_completo)
        exec_globals = {}

        # --- SILENZIAMENTO DELL'OUTPUT ---
        # Salviamo i vecchi flussi e li deviamo su una stringa vuota
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        sys.stdout = io.StringIO()
        sys.stderr = io.StringIO()

        try:
            exec(codice_completo, exec_globals)
            q.put(True)
        finally:
            # Ripristiniamo i flussi originali in ogni caso
            sys.stdout = old_stdout
            sys.stderr = old_stderr

    except:
        q.put(False)


class CodeOracle:
    def evaluate(self, codice, test_suite):
        q = multiprocessing.Queue()
        p = multiprocessing.Process(target=_run_test, args=(f"{codice}\n\n{test_suite}", q))
        p.start()
        p.join(3)
        if p.is_alive(): p.terminate(); return False
        return q.get() if not q.empty() else False


def get_votes_safely(item):
  # 1. Se il task è stato risolto dall'Auditor, usiamo il suo verdetto finale
  if "valutazione_auditor" in item:
    voto = item["valutazione_auditor"].get("verdetto_finale")
    if voto is not None:
      return [int(voto)]

  # 2. Altrimenti procedi con la logica standard della giuria
  voti = []
  if "storia_dibattito" in item and item["storia_dibattito"]:
    round_keys = sorted(
        [int(r) for r in item["storia_dibattito"].keys()], reverse=True
    )
    for r in round_keys:
      round_data = item["storia_dibattito"][str(r)]
      voti = [
          int(val["voto"])
          for val in round_data.values()
          if isinstance(val, dict) and "voto" in val
      ]
      if voti:
        break

  if not voti and "valutazioni_round_0" in item:
    voti = [
        int(val["voto"])
        for val in item["valutazioni_round_0"].values()
        if isinstance(val, dict) and "voto" in val
    ]

  return voti


def run_evaluation():
    oracle = CodeOracle()
    files = ["data/01_tasks_resolved.json", "data/02_tasks_resolved_post_debate.json", "data/03_auditor_verdicts.json"]
    report = []

    print(f"{'TASK ID':<20} | {'GIURIA':<6} | {'REALTÀ':<6} | {'ACCURATEZZA'}")
    print("-" * 60)

    for f_path in files:
        if not os.path.exists(f_path): continue
        with open(f_path, "r", encoding="utf-8") as f:
            try:
                tasks = json.load(f)
            except:
                continue

        for item in tasks:
            task_id = item["task_id"]
            dati = item["dati_originali"]

            # Estrazione voti sicura
            voti = get_votes_safely(item)

            if not voti:
                print(f"{task_id:<20} | N/A    | {'FAIL':<6} | Dati mancanti")
                continue

            voto_medio = round(sum(voti) / len(voti), 2)
            giuria_pass = voto_medio >= 3
            realtà_pass = oracle.evaluate(dati["candidate_solution"], dati["test_suite"])

            corretto = (giuria_pass == realtà_pass)
            print(
                f"{task_id:<20} | {'PASS' if giuria_pass else 'FAIL':<6} | {'PASS' if realtà_pass else 'FAIL':<6} | {'✅' if corretto else '❌'}")

            report.append({
                "task_id": task_id,
                "voto_medio": voto_medio,
                "giuria_verdict": "PASS" if giuria_pass else "FAIL",
                "ground_truth": "PASS" if realtà_pass else "FAIL",
                "is_accurate": corretto
            })

    with open("data/03_final_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)
    print("-" * 60)
    print("Report salvato in data/03_final_report.json. Puoi staccare!")


if __name__ == "__main__":
    run_evaluation()