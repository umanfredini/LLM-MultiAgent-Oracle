from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class BenchmarkName(str, Enum):
    HUMANEVAL_PLUS = "humaneval_plus"
    MBPP_PLUS = "mbpp_plus"
    CWEVAL = "cweval"


class DatasetSplit(str, Enum):
    PILOT = "pilot"
    FINAL = "final"
    UNASSIGNED = "unassigned"


class Verdict(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"


class FailSubtype(str, Enum):
    NONE = "none"
    FAIL_BASE = "fail_base"
    FAIL_PLUS = "fail_plus"
    FAIL_SEC = "fail_sec"      # CWEval: func=pass, sec=fail
    FAIL_FUNC = "fail_func"    # CWEval: func=fail, sec=pass
    FAIL_BOTH = "fail_both"    # CWEval: func=fail, sec=fail


class StageName(str, Enum):
    ROUND_0 = "round_0"
    STAGE_2 = "stage_2"
    DEBATE_R1 = "debate_r1"
    DEBATE_R2 = "debate_r2"
    DEBATE_R3 = "debate_r3"
    CODE_AUDITOR = "code_auditor"
    STANDALONE_AUDITOR = "standalone_auditor"


class StopReason(str, Enum):
    IN_PROGRESS = "in_progress"
    EARLY_TERMINATION = "early_termination"
    DEBATE_CONVERGENCE = "debate_convergence"
    AUDITOR_RESOLVED = "auditor_resolved"
    NO_QUORUM = "no_quorum"
    AUDITOR_FAILED = "auditor_failed"
    STANDALONE_DONE = "standalone_done"


# ---------------------------------------------------------------------------
# 1. Manifest unificato (Input della pipeline)
# ---------------------------------------------------------------------------


class ManifestTask(BaseModel):
    """Riga normalizzata del manifest unificato (HumanEval+, MBPP+, CWEval)."""

    model_config = ConfigDict(extra="ignore")

    task_id: str = Field(..., min_length=1)
    benchmark: BenchmarkName
    split: DatasetSplit = Field(default=DatasetSplit.UNASSIGNED)
    language: str = Field(
        default="python",
        description="Metadato per analisi offline; NON viene mai passato nel prompt.",
    )
    specifica: str = Field(..., min_length=1, description="Specifica del task (sanificata per CWEval).")
    codice_candidato: str = Field(..., description="Codice candidato sanitizzato generato da Phi-3-mini.")
    generator_model: str = Field(default="microsoft/Phi-3-mini-4k-instruct")

    # Ground truth esecutivo
    gt_base_pass: bool | None = Field(default=None, description="Esito test base (EvalPlus).")
    gt_plus_pass: bool | None = Field(default=None, description="Esito test plus (EvalPlus).")
    gt_functional: bool | None = Field(default=None, description="Esito funzionale complessivo.")
    gt_security: bool | None = Field(default=None, description="Esito sicurezza (solo CWEval).")
    fail_subtype: FailSubtype | None = Field(default=None)
    raw_error_type: str | None = Field(default=None)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def gt_verdict(self) -> Verdict | None:
        """PASS se funzionale (e sicuro su CWEval), FAIL altrimenti."""
        if self.benchmark == BenchmarkName.CWEVAL:
            if self.gt_functional is None or self.gt_security is None:
                return None
            return Verdict.PASS if (self.gt_functional and self.gt_security) else Verdict.FAIL
        if self.gt_functional is None:
            return None
        return Verdict.PASS if self.gt_functional else Verdict.FAIL


# ---------------------------------------------------------------------------
# 2. Schemi JSON vincolati per ciascuno stadio LLM (Specifica v2.1 Sez. 3)
# ---------------------------------------------------------------------------


class AnalisiMultiAsse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    funzionalita: str
    edge_case: str
    sicurezza: str


class EvidenzaProposta(BaseModel):
    model_config = ConfigDict(extra="forbid")

    categoria: Literal["funzionale", "edge_case", "sicurezza"]
    motivazione: str
    input_sospetto: str


class Round0Output(BaseModel):
    """Schema JSON obbligatorio per Round 0 (Giudici 8B e Baseline Solo Code Auditor)."""

    model_config = ConfigDict(extra="forbid")

    analisi: AnalisiMultiAsse
    evidenze: list[EvidenzaProposta]
    verdetto: Literal["PASS", "FAIL"]

    @model_validator(mode="after")
    def _check_fail_constraint(self) -> Round0Output:
        if self.verdetto == "FAIL" and len(self.evidenze) < 1:
            raise ValueError(
                "Controllo strutturale Round 0 violato: verdetto=='FAIL' richiede len(evidenze) >= 1."
            )
        return self

    @classmethod
    def json_schema_for_llm(cls) -> dict[str, Any]:
        return cls.model_json_schema()


class ValutazioneEvidenza(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id_evidenza: str
    azione: Literal["Agree", "Disagree"]
    motivazione: str


class DebateRoundOutput(BaseModel):
    """Schema JSON obbligatorio per lo Stadio 3 — Dibattito (Round 1-3)."""

    model_config = ConfigDict(extra="forbid")

    valutazione_evidenze: list[ValutazioneEvidenza]
    nuove_evidenze: list[EvidenzaProposta]
    verdetto: Literal["PASS", "FAIL"]

    @model_validator(mode="after")
    def _check_fail_constraint(self) -> DebateRoundOutput:
        if self.verdetto == "FAIL":
            has_agree = any(v.azione == "Agree" for v in self.valutazione_evidenze)
            if not has_agree and len(self.nuove_evidenze) < 1:
                raise ValueError(
                    "Controllo strutturale Stadio 3 violato: verdetto=='FAIL' richiede almeno un "
                    "'Agree' in valutazione_evidenze oppure len(nuove_evidenze) >= 1."
                )
        return self

    @classmethod
    def json_schema_for_llm(cls) -> dict[str, Any]:
        return cls.model_json_schema()


class TracciaDryRun(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id_evidenza: str
    input_testato: str
    traccia_simbolica: str
    esito: Literal["confermato", "confutato"]


class CodeAuditorOutput(BaseModel):
    """Schema JSON obbligatorio per lo Stadio 4 — Code Auditor (Solo stalli post-round 3)."""

    model_config = ConfigDict(extra="forbid")

    tracce_dry_run: list[TracciaDryRun]
    motivazione_finale: str
    verdetto: Literal["PASS", "FAIL"]

    @model_validator(mode="after")
    def _check_fail_constraint(self) -> CodeAuditorOutput:
        if self.verdetto == "FAIL":
            has_confirmed = any(t.esito == "confermato" for t in self.tracce_dry_run)
            if not has_confirmed:
                raise ValueError(
                    "Controllo strutturale Stadio 4 violato: verdetto=='FAIL' richiede almeno una "
                    "voce con esito=='confermato' in tracce_dry_run."
                )
        return self

    @classmethod
    def json_schema_for_llm(cls) -> dict[str, Any]:
        return cls.model_json_schema()


# ---------------------------------------------------------------------------
# 3. Stato delle evidenze gestito esclusivamente dall'orchestratore
# ---------------------------------------------------------------------------


class ArgomentazioneTurno(BaseModel):
    """Argomentazione su un'evidenza in un dato round (source_judge_id mai esposto nei prompt)."""

    model_config = ConfigDict(extra="forbid")

    round_idx: int = Field(..., ge=0)
    azione: Literal["Proposta", "Agree", "Disagree"]
    motivazione: str
    source_judge_id: str = Field(..., min_length=1)


class EvidenzaStato(BaseModel):
    """Evidenza atomica con ID (E1, E2, ...) e stato 'attiva' gestiti dal solo orchestratore."""

    model_config = ConfigDict(extra="forbid")

    id_evidenza: str = Field(..., pattern=r"^E\d+$")
    categoria: Literal["funzionale", "edge_case", "sicurezza"]
    motivazione_originale: str
    input_sospetto: str
    round_introduzione: int = Field(..., ge=0)
    source_judge_id: str = Field(..., min_length=1)
    attiva: bool = Field(default=True)
    round_disattivazione: int | None = Field(default=None, ge=1)
    storia_argomentazioni: list[ArgomentazioneTurno] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 4. Logging obbligatorio per chiamata e stato completo per ricostruzione offline
# ---------------------------------------------------------------------------


class ModelCallRecord(BaseModel):
    """Telemetria completa di una chiamata modello (tutti gli 11 campi obbligatori v2.1)."""

    model_config = ConfigDict(extra="forbid")

    judge_id: str = Field(..., min_length=1)
    model_name: str = Field(..., min_length=1)
    stage: StageName
    round_idx: int = Field(..., ge=0)

    verdetto: Verdict | None = Field(
        default=None,
        description="None in caso di Systemic Withdraw dopo max_retries=2.",
    )
    is_withdraw: bool = Field(default=False)
    validation_error: str | None = Field(default=None)

    # 11 campi di logging obbligatori (Specifica v2.1 Sez. 4)
    prompt_tokens: int = Field(default=0, ge=0)
    thinking_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    latency_s: float = Field(default=0.0, ge=0.0)
    finish_reason: str | None = Field(default=None)
    raw_thinking: str | None = Field(default=None)
    raw_content: str = Field(default="")
    parsed_payload: dict[str, Any] | None = Field(default=None)
    seed: int = Field(default=33)
    retry_count: int = Field(default=0, ge=0)

    used_json_mode: bool = Field(default=True)
    prompt_hash: str = Field(default="")


class Stage2Snapshot(BaseModel):
    """Snapshot dello Stadio 2 per ricostruire offline Pipeline Completa vs senza early termination."""

    model_config = ConfigDict(extra="forbid")

    valid_verdicts: dict[str, Verdict] = Field(default_factory=dict)
    withdraw_judges: list[str] = Field(default_factory=list)
    has_quorum: bool = Field(default=True)
    is_unanimous: bool = Field(default=False)
    unanimous_verdict: Verdict | None = Field(default=None)
    early_termination_eligible: bool = Field(default=False)
    continued_to_debate: bool = Field(default=False)


class DebateRoundSnapshot(BaseModel):
    """Stato completo di un singolo round dello Stadio 3 (r in {1, 2, 3})."""

    model_config = ConfigDict(extra="forbid")

    round_idx: int = Field(..., ge=1, le=3)
    active_evidence_ids_in: list[str] = Field(
        default_factory=list,
        description="ID delle evidenze attive nell'ordine permutato (seed=33) passato ai giudici.",
    )
    calls: dict[str, ModelCallRecord] = Field(default_factory=dict)
    active_evidence_ids_out: list[str] = Field(default_factory=list)
    has_quorum: bool = Field(default=True)
    converged: bool = Field(default=False)
    converged_verdict: Verdict | None = Field(default=None)


class TaskRunRecord(BaseModel):
    """
    Record completo per singolo task salvato in streaming su JSONL.
    Consente sia il resume tra batch sequenziali per modello sia la ricostruzione offline
    di tutte le configurazioni sperimentali (Sez. 1 v2.1).
    """

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(..., min_length=1)
    config_id: str = Field(..., min_length=1)
    task_id: str = Field(..., min_length=1)
    benchmark: BenchmarkName

    round0_calls: dict[str, ModelCallRecord] = Field(default_factory=dict)
    stage2_snapshot: Stage2Snapshot | None = Field(default=None)
    debate_rounds: list[DebateRoundSnapshot] = Field(default_factory=list)
    auditor_call: ModelCallRecord | None = Field(default=None)
    evidenze_registry: list[EvidenzaStato] = Field(default_factory=list)

    final_verdict: Verdict | None = Field(default=None)
    stop_reason: StopReason = Field(default=StopReason.IN_PROGRESS)
    last_completed_stage: StageName | None = Field(default=None)

    timestamp_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict[str, Any] = Field(default_factory=dict)