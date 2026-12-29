from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class RunMode(str, Enum):
    EXTENDED_PIPELINE = "extended_pipeline"      # 4 stadi (run estesa per ricostruzione offline)
    STANDALONE_AUDITOR = "standalone_auditor"    # Solo Code Auditor (schema/prompt Round 0)
    NO_DEBATE_AUDITOR = "no_debate_auditor"      # Opzionale: Round 0 -> Code Auditor sui disaccordi


class VLLMServerProfile(BaseModel):
    """Parametri server vLLM tracciati per riproducibilita (es. 8B su 16k vs 31B 4-bit su 8k/fp8)."""

    model_config = ConfigDict(extra="forbid")

    max_model_len: int = Field(default=16384, ge=1024)
    kv_cache_dtype: str = Field(default="auto")
    gpu_memory_utilization: float = Field(default=0.90, gt=0.1, le=0.99)
    quantization: str | None = Field(default=None)
    tensor_parallel_size: int = Field(default=1, ge=1)


class ModelConfig(BaseModel):
    """Configurazione di un singolo modello valutatore (Specifica v2.1 Sez. 4)."""

    model_config = ConfigDict(extra="forbid")

    model_name: str = Field(..., min_length=1, description="Identificativo modello esposto da vLLM.")
    family: str = Field(..., min_length=1, description="Famiglia modello (per vincolo 4 famiglie disgiunte).")
    role: Literal["judge", "auditor"]
    size_bucket: Literal["8B", "31B"]

    # Connessione OpenAI-compatibile (vLLM)
    base_url: str = Field(default="http://localhost:8000/v1", min_length=1)
    api_key_env: str = Field(default="VLLM_API_KEY")

    # Canale system dedicato esclusivamente al trigger nativo di reasoning
    system_prompt_text: str | None = Field(
        default=None,
        description="Stringa esatta nel turno system (es. 'detailed thinking on' per Nemotron).",
    )
    system_prompt_file: str | None = Field(
        default=None,
        description="Percorso opzionale a file system ufficiale (es. SYSTEM_PROMPT.txt di Ministral).",
    )
    enable_thinking: bool = Field(
        default=False,
        description="Passa extra_body chat_template_kwargs={'enable_thinking': True} su vLLM.",
    )
    thinking_delimiters: list[str] = Field(
        default_factory=lambda: ["<think>", "</think>"],
        min_length=2,
        max_length=2,
        description="Coppia [open_tag, close_tag] per separare raw_thinking se non in reasoning_content.",
    )

    # Decoding uniforme v2.1
    temperature: float = Field(default=0.6, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    max_tokens: int = Field(default=4096, ge=256)
    seed: int = Field(default=33)
    max_retries: int = Field(default=2, ge=0)

    # Controllo JSON mode e concorrenza asincrona
    use_json_mode: bool = Field(
        default=True,
        description="Usa structured output / JSON mode nativo di vLLM.",
    )
    allow_json_fallback: bool = Field(
        default=True,
        description="Consente fallback a generazione libera + estrattore tollerante se JSON mode confligge con <think>.",
    )
    timeout_s: float = Field(default=180.0, gt=0.0)
    max_concurrency: int = Field(default=8, ge=1)

    vllm_profile: VLLMServerProfile = Field(default_factory=VLLMServerProfile)

    @model_validator(mode="after")
    def _validate_system_trigger(self) -> ModelConfig:
        if self.system_prompt_text is not None and self.system_prompt_file is not None:
            raise ValueError(
                "Specificare al massimo uno tra 'system_prompt_text' e 'system_prompt_file'."
            )
        return self


class ModelsRegistry(BaseModel):
    """Catalogo modelli caricato da configs/models.yaml."""

    model_config = ConfigDict(extra="forbid")

    generator_family: str = Field(
        default="microsoft",
        description="Famiglia esterna del generatore (Phi-3-mini), deve restare disgiunta dai valutatori.",
    )
    models: dict[str, ModelConfig] = Field(..., min_length=1)


class PromptTemplatesConfig(BaseModel):
    """Percorsi dei 3 template zero-shot (inviati nel turno user)."""

    model_config = ConfigDict(extra="forbid")

    round0: str = Field(default="prompts/templates/round0.md")
    debate: str = Field(default="prompts/templates/debate.md")
    auditor: str = Field(default="prompts/templates/auditor.md")


class ExperimentConfig(BaseModel):
    """Definizione completa di una run sperimentale v2.1."""

    model_config = ConfigDict(extra="forbid")

    config_id: str = Field(..., min_length=1)
    description: str = Field(default="")
    models_config_path: str = Field(default="configs/models.yaml")
    manifest_path: str = Field(..., min_length=1)
    output_path: str = Field(..., min_length=1)

    run_mode: RunMode = Field(default=RunMode.EXTENDED_PIPELINE)
    judge_keys: list[str] = Field(
        default_factory=list,
        description="Le 3 chiavi dei giudici 8B in configs/models.yaml.",
    )
    auditor_key: str = Field(..., min_length=1, description="Chiave del Code Auditor in configs/models.yaml.")

    # Parametri macchina a stati (Sez. 1-3 v2.1 — nessuna stagnazione)
    max_debate_rounds: int = Field(default=3, ge=1, le=3)
    min_quorum: int = Field(default=2, ge=2)
    permutation_seed: int = Field(default=33)

    # Flag run estesa (ricostruzione offline delle configurazioni 1-5)
    continue_on_unanimous_fail: bool = Field(default=True)
    continue_on_unanimous_pass: bool = Field(default=False)

    # Scheduling sequenziale (1 solo modello in VRAM alla volta)
    batch_per_model: bool = Field(default=True)

    prompts: PromptTemplatesConfig = Field(default_factory=PromptTemplatesConfig)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_run_topology(self) -> ExperimentConfig:
        if self.run_mode != RunMode.STANDALONE_AUDITOR:
            if len(self.judge_keys) != 3:
                raise ValueError(
                    f"run_mode='{self.run_mode.value}' richiede esattamente 3 giudici in 'judge_keys'."
                )
            if len(set(self.judge_keys)) != 3:
                raise ValueError("Le chiavi in 'judge_keys' devono essere tutte distinte.")
            if self.auditor_key in self.judge_keys:
                raise ValueError("'auditor_key' non puo coincidere con uno dei giudici 8B.")
        return self


class LoadedExperiment(BaseModel):
    """Bundle validato (esperimento + catalogo modelli) con controllo famiglie disgiunte."""

    model_config = ConfigDict(extra="forbid")

    experiment: ExperimentConfig
    models: ModelsRegistry

    @model_validator(mode="after")
    def _validate_references_and_families(self) -> LoadedExperiment:
        available = set(self.models.models.keys())
        active_keys = (
            [self.experiment.auditor_key]
            if self.experiment.run_mode == RunMode.STANDALONE_AUDITOR
            else [*self.experiment.judge_keys, self.experiment.auditor_key]
        )

        missing = [k for k in active_keys if k not in available]
        if missing:
            raise ValueError(
                f"Chiavi modello mancanti in models.yaml: {sorted(set(missing))}. "
                f"Disponibili: {sorted(available)}"
            )

        # Controllo ruoli
        if self.experiment.run_mode != RunMode.STANDALONE_AUDITOR:
            for jk in self.experiment.judge_keys:
                if self.models.models[jk].role != "judge":
                    raise ValueError(f"Il modello '{jk}' deve avere role='judge'.")
        if self.models.models[self.experiment.auditor_key].role != "auditor":
            raise ValueError(f"Il modello '{self.experiment.auditor_key}' deve avere role='auditor'.")

        # Controllo famiglie disgiunte (4 valutatori + 5a famiglia generatore)
        gen_family = self.models.generator_family.strip().lower()
        seen_families: dict[str, str] = {}
        for k in active_keys:
            fam = self.models.models[k].family.strip().lower()
            if fam == gen_family:
                raise ValueError(
                    f"Violazione famiglie disgiunte: '{k}' appartiene alla stessa famiglia "
                    f"del generatore ('{self.models.generator_family}')."
                )
            if fam in seen_families:
                raise ValueError(
                    f"Violazione famiglie disgiunte: '{k}' e '{seen_families[fam]}' "
                    f"condividono la famiglia '{self.models.models[k].family}'."
                )
            seen_families[fam] = k

        return self

    def get_model(self, model_key: str) -> ModelConfig:
        return self.models.models[model_key]


def _load_yaml(path: str | Path) -> dict[str, Any]:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"File di configurazione non trovato: {file_path}")
    with file_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Il file YAML {file_path} deve contenere una mappatura chiave-valore.")
    return data


def load_models_registry(path: str | Path) -> ModelsRegistry:
    return ModelsRegistry.model_validate(_load_yaml(path))


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    return ExperimentConfig.model_validate(_load_yaml(path))


def load_experiment_bundle(
    experiment_path: str | Path,
    models_path: str | Path | None = None,
) -> LoadedExperiment:
    """Carica e valida insieme esperimento, modelli e vincolo delle famiglie disgiunte."""
    experiment = load_experiment_config(experiment_path)
    resolved_models_path = models_path if models_path is not None else experiment.models_config_path
    models = load_models_registry(resolved_models_path)
    return LoadedExperiment(experiment=experiment, models=models)