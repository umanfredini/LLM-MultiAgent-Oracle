import ast
import json
from collections import Counter
from pathlib import Path

TARGETS = [
    ("humaneval_plus", Path("data/raw/humaneval_plus/phi3_mini.jsonl"), 164),
    ("mbpp_plus", Path("data/raw/mbpp_plus/phi3_mini.jsonl"), 378),
]

for name, path, expected in TARGETS:
    print(f"\n=== AUDIT: {name} ({path}) ===")
    if not path.exists():
        print("  FILE NON TROVATO")
        continue

    total_lines = 0
    bad_json = 0
    empty_sol = 0
    unclosed_fence = 0
    syntax_err = 0
    ids = []

    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f, 1):
            if not line.strip():
                continue
            total_lines += 1
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                bad_json += 1
                print(f"  [!] Riga {idx}: JSON non valido")
                continue

            ids.append(rec.get("task_id"))
            sol = (rec.get("solution") or "").strip()
            raw = rec.get("raw_output") or ""

            if not sol:
                empty_sol += 1
            if raw.count("```") % 2 != 0:
                unclosed_fence += 1
            if sol:
                try:
                    ast.parse(sol)
                except SyntaxError:
                    syntax_err += 1

    counts = Counter(ids)
    dups = {k: v for k, v in counts.items() if v > 1}
    print(f"  Righe valide:       {total_lines} (attese: {expected})")
    print(f"  task_id unici:      {len(counts)}")
    print(f"  Duplicati:          {len(dups)}")
    print(f"  JSON corrotti:      {bad_json}")
    print(f"  Solution vuote:     {empty_sol}")
    print(f"  Fence non chiusi:   {unclosed_fence}  (indizio di troncamento a max_new_tokens)")
    print(f"  Errori ast.parse:   {syntax_err}  (grezzo prima di evalplus.sanitize)")
