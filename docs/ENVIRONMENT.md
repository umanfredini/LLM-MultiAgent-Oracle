# Execution Environment

## Workstation Hardware (SesaLab, UNISA)
- **GPU:** NVIDIA GeForce RTX 4090 (24,564 MiB VRAM)
- **NVIDIA Driver:** 610.60
- **System RAM:** 63.7 GB
- **Host OS:** Windows 10 (Build 10.0.26300.9974)
- **Storage layout:** `C:` near capacity (shared lab user `tesisti`); all project files, Conda env, temp files, and Hugging Face cache isolated on `D:\umanfredini\`.

## Phase 2 Generator Environment (Windows Native)
- **Prefix:** `D:\umanfredini\conda_env` (Python 3.12, Miniconda)
- **Backend:** PyTorch (`cu126`) + `transformers 5.27.1` + `accelerate` + `datasets`
- **HF Cache:** `D:\umanfredini\hf_cache` (via `HF_HOME`)
- **Exact package snapshot:** `configs/requirements-gen-win.txt`

## Known Lab Constraints (WSL2 / Docker)
- Installed WSL2 (`2.4.11.0`, kernel `5.15.167.4-1`) on Windows build `26300` combined with full `C:` drive triggered repeated `HCS_E_CONNECTION_TIMEOUT` and `CreateInstance/E_FAIL` freezes during heavy I/O and GPU imports.
- Standard user lacks administrator privileges to run `wsl --update` or restart `vmcompute`/`WslService`.
- Mitigation: Phase 2 candidate generation decoupled onto Windows native (`D:`). Evaluator server (Phase 3+) remains backend-agnostic via OpenAI-compatible HTTP API (`vLLM` once WSL2 is updated/migrated, or `llama-server` CUDA natively on Windows).
