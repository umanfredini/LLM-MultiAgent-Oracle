import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM_PROMPT = (
    "You are an expert Python programmer. Return only valid, self-contained "
    "Python code inside a single ```python``` code block, with no explanations."
)


def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[0].strip()
    return text.strip()


def load_benchmark(name: str):
    if name == "humaneval_plus":
        ds = load_dataset("evalplus/humanevalplus", split="test")
        rows = []
        for r in ds:
            rows.append({
                "task_id": r["task_id"],
                "prompt_raw": r["prompt"],
                "user_msg": (
                    "Complete the following Python function. Include any required imports "
                    "and the full function definition.\n\n"
                    f"```python\n{r['prompt']}\n```"
                ),
            })
        return rows

    if name == "mbpp_plus":
        ds = load_dataset("evalplus/mbppplus", split="test")
        rows = []
        for r in ds:
            first_test = r["test_list"][0] if r.get("test_list") else ""
            rows.append({
                "task_id": f"Mbpp/{r['task_id']}",
                "prompt_raw": r["prompt"],
                "user_msg": (
                    "Write a Python function to solve the task below. "
                    f"Your function must pass this assertion:\n{first_test}\n\n"
                    f"Task:\n{r['prompt']}"
                ),
            })
        return rows

    raise ValueError(f"Benchmark non supportato: {name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", required=True, choices=["humaneval_plus", "mbpp_plus"])
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="microsoft/Phi-3-mini-4k-instruct")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--limit", type=int, default=0, help="0 = tutti i task")
    args = parser.parse_args()

    hf_home = os.environ.get("HF_HOME", "")
    if not hf_home or hf_home.upper().startswith("C:"):
        print(
            "ERRORE SICUREZZA: HF_HOME non impostato o punta su C:.\n"
            'Impostalo su D: prima di lanciare ($env:HF_HOME = "D:\\umanfredini\\hf_cache").',
            file=sys.stderr,
        )
        sys.exit(1)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done_ids = set()
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    done_ids.add(json.loads(line)["task_id"])

    tasks = load_benchmark(args.benchmark)
    if args.limit > 0:
        tasks = tasks[: args.limit]

    pending = [t for t in tasks if t["task_id"] not in done_ids]
    print(f"[{args.benchmark}] Totale: {len(tasks)} | Gia fatti: {len(done_ids)} | Da fare: {len(pending)}")
    if not pending:
        print("Tutti i task richiesti sono gia presenti nel file JSONL.")
        return

    print(f"Caricamento modello {args.model} su GPU (cache: {hf_home})...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map="auto", use_kernels=False
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, device_map="auto", use_kernels=False
        )
    model.eval()

    with out_path.open("a", encoding="utf-8") as fout:
        for item in tqdm(pending, desc=f"{args.benchmark} ({args.model.split('/')[-1]})"):
            t0 = time.perf_counter()
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": item["user_msg"]},
            ]
            prompt_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = tokenizer(
                prompt_text, return_tensors="pt", add_special_tokens=False
            ).to(model.device)
            with torch.no_grad():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            gen_ids = output_ids[0][inputs["input_ids"].shape[1] :]
            raw_output = tokenizer.decode(gen_ids, skip_special_tokens=True)
            solution = extract_code(raw_output)
            elapsed = round(time.perf_counter() - t0, 3)

            record = {
                "task_id": item["task_id"],
                "benchmark": args.benchmark,
                "model": args.model,
                "solution": solution,
                "raw_output": raw_output,
                "elapsed_s": elapsed,
            }
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            fout.flush()

    print(f"Completato! Salvato in: {out_path}")


if __name__ == "__main__":
    main()

