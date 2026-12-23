# Technical Decisions Log (ADR)

## ADR-001 — Isolation on Secondary Drive (`D:\umanfredini`)
- **Context:** Shared workstation account (`tesisti`) with exhausted space on `C:` causing wheel corruption and WSL2 VM freezes.
- **Decision:** Relocate repository, Conda environment (`--prefix`), `TEMP`/`TMP`, and `HF_HOME` exclusively to `D:\umanfredini\`.
- **Consequence:** Zero disk contention on `C:` and clean separation from other lab users' environments.

## ADR-002 — Windows Native `transformers` for Phase 2 Candidate Generation
- **Context:** `vLLM` requires Linux/WSL2, currently unstable without admin-level `wsl --update`.
- **Decision:** Run `microsoft/Phi-3-mini-4k-instruct` offline generation natively on Windows via PyTorch CUDA (`bfloat16`, deterministic greedy decoding `do_sample=False`, `max_new_tokens=512`).
- **Consequence:** Preserves identical model weights and greedy decoding semantics while unblocking dataset generation. Evaluator pipeline (Phase 3+) remains decoupled behind an OpenAI-compatible API.

## ADR-003 — Disable External Hub Kernels (`use_kernels=False`) on Windows
- **Context:** `transformers 5.27.1` attempts to load `kernels-community/liger-kernels` by default, which requires `triton` (unavailable natively on Windows).
- **Decision:** Load the generator model with `use_kernels=False` and standard PyTorch CUDA kernels.
- **Consequence:** Eliminates `ModuleNotFoundError: No module named 'triton'` with no impact on output correctness.

## ADR-004 — Resumable Streaming JSONL Output & Safety Guards
- **Context:** Remote lab sessions (AnyDesk) have time limits and risk interruption.
- **Decision:** Flush each generated task immediately to append-only `.jsonl`, skip completed `task_id`s on restart, and abort if `HF_HOME` is unset or points to `C:`.
- **Consequence:** Interruptions lose at most the single in-flight sample; partial progress is preserved.
