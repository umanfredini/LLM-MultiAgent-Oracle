# Experiment & Generation Run Log

| Date | Phase | Benchmark | Script | Model | Backend / Decoding | Output File | Rows (Unique) | Notes |
|---|---|---|---|---|---|---|---|---|
| 2026-12-23 | Phase 2 (Smoke) | HumanEval+ | `scripts/generate_phi3.py` | `microsoft/Phi-3-mini-4k-instruct` | `transformers 5.27.1`, `bf16`, `do_sample=False` (`temp=0.0`), `max_new_tokens=512`, `use_kernels=False` | `runs/smoke/phi3_humaneval_smoke.jsonl` | 5 / 5 | Smoke test passed on RTX 4090 (Windows native, `D:`). |
| 2026-12-23 | Phase 2 (Gen) | HumanEval+ | `scripts/generate_phi3.py` | `microsoft/Phi-3-mini-4k-instruct` | `transformers 5.27.1`, `bf16`, `do_sample=False` (`temp=0.0`), `max_new_tokens=512`, `use_kernels=False` | `data/raw/humaneval_plus/phi3_mini.jsonl` | 164 / 164 | Audit OK: 0 dup, 0 corrupt, 0 empty, 2 unclosed fences, 2 raw `ast.parse` errors. |
| 2026-12-23 | Phase 2 (Gen) | MBPP+ | `scripts/generate_phi3.py` | `microsoft/Phi-3-mini-4k-instruct` | `transformers 5.27.1`, `bf16`, `do_sample=False` (`temp=0.0`), `max_new_tokens=512`, `use_kernels=False` | `data/raw/mbpp_plus/phi3_mini.jsonl` | 378 / 378 | Audit OK: 0 dup, 0 corrupt, 0 empty, 0 unclosed fences, 1 raw `ast.parse` error. |
