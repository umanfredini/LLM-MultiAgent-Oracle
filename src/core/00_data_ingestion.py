import json
import gzip
import urllib.request
import os
import re
from openai import OpenAI

# 1. Setup
client = OpenAI(base_url="http://127.0.0.1:2345/v1", api_key="lm-studio")
MODEL_NAME = "phi-3.1-mini-4k-instruct"


def load_humaneval_direct():
    print("Scaricando il dataset HumanEval...")
    url = "https://github.com/openai/human-eval/raw/master/data/HumanEval.jsonl.gz"
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req) as response:
        with gzip.GzipFile(fileobj=response) as f:
            dataset = [json.loads(line.decode('utf-8')) for line in f]
    return dataset


def clean_generated_code(raw_code):
    """
    Rimuove chirurgicamente Markdown, backticks e chiacchiere conversazionali.
    """
    # 1. Rimuove blocchi markdown ```python, ```py, ```
    cleaned = re.sub(r'```python|```py|```', '', raw_code, flags=re.IGNORECASE)

    # 2. Rimuove frasi di cortesia tipiche dell'assistente (il "rumore" che inquina i giudici)
    lines = cleaned.strip().split('\n')
    filtered_lines = []
    for line in lines:
        # Se la riga contiene frasi tipiche di chat, le ignoriamo
        if any(trigger in line.lower() for trigger in ["ecco", "sure", "here is", "the code", "i hope"]):
            continue
        filtered_lines.append(line)

    return '\n'.join(filtered_lines).strip()


def generate_candidate_solutions():
    dataset = load_humaneval_direct()
    risultati = []
    num_problemi = 164

    # System Prompt Blindato: Impediamo al modello di comportarsi da assistente
    SYSTEM_PROMPT = """Sei un generatore di codice Python puro.
    REGOLE:
    1. Restituisci SOLO il codice sorgente. 
    2. VIETATO Markdown, backticks, spiegazioni o conversazione.
    3. Se il tuo output contiene altro che non sia codice Python, il sistema fallirà.
    """

    print(f"\nInizio generazione (PROMPT BLINDATO) per {num_problemi} problemi...")

    for i in range(num_problemi):
        task = dataset[i]
        task_id = task["task_id"]
        prompt_code = task["prompt"]

        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            "Completa la seguente funzione Python.\n\n"
                            "<problema>\n"
                            f"{prompt_code}\n"
                            "</problema>\n\n"
                        )
                    }
                ],
                temperature=0.2,  # Basso per determinismo
            )

            raw_code = response.choices[0].message.content
            final_code = clean_generated_code(raw_code)

            risultati.append({
                "task_id": task_id,
                "prompt": prompt_code,
                "candidate_solution": final_code,
                "canonical_solution": task["canonical_solution"],
                "test_suite": task["test"]
            })
            print(f"✅ {task_id} generato e pulito.")

        except Exception as e:
            print(f"❌ Errore sul {task_id}: {e}")

    os.makedirs("data", exist_ok=True)
    with open(os.path.join("data", "00_candidate_solutions.json"), "w", encoding="utf-8") as f:
        json.dump(risultati, f, indent=4)

    print(f"\nFinito! Dataset blindato salvato.")


if __name__ == "__main__":
    generate_candidate_solutions()