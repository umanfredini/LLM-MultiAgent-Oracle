from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class BenchmarkName(str, Enum):
    HUMANEVAL_PLUS = "humaneval_plus"
    MBPP_PLUS = "mbpp_plus"
    CWEVAL = "cweval"


class Verdict(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"


class StopReason(str, Enum):
    SINGLE_TURN = "single_turn"
    CONSENSUS = "consensus"
    MAX_ROUNDS = "max_rounds"
    ERROR = "error"


class ManifestTask(BaseModel):
    """Riga normalizzata del manifest unificato (HumanEval+, MBPP+, CWEval)."""

    model_config = ConfigDict(extra="ignore")

    task_id: str = Field(..., min_length=1)
    benchmark: BenchmarkName
    language: str = Field(default="python")
    prompt: str = Field(..., min_length=1)
    candidate_code: str = Field(..., description="Codice candidato dopo sanitization.")
    generator_model: str = Field(default="microsoft/Phi-3-mini-4k-instruct")

    gt_functional: bool | None = Field(
        default=None, description="True se passa i test funzionali (base+plus o CWEval func)."
    )
    gt_security: bool | None = Field(
        default=None, description="True se passa i test di sicurezza (solo CWEval)."
    )
    raw_error_type: str | None = Field(
        default=None,
        description="Tipo errore esecutivo (es. SyntaxError, AssertionError, Timeout, CWE-xxx).",
    )
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def gt_verdict(self) -> Verdict | None:
        """Restituisce il verdetto ground truth complessivo, se disponibile."""
        if self.benchmark == BenchmarkName.CWEVAL:
            if self.gt_functional is None or self.gt_security is None:
                return None
            return Verdict.PASS if (self.gt_functional and self.gt_security) else Verdict.FAIL
        if self.gt_functional is None:
            return None
        return Verdict.PASS if self.gt_functional else Verdict.FAIL


class AgentOutput(BaseModel):
    """
    Contratto JSON rigoroso richiesto all'LLM (Structured Outputs / Guided Decoding).
    Nessun confidence score per scelta di protocollo.
    """

    model_config = ConfigDict(extra="forbid")

    verdict: Literal["PASS", "FAIL"] = Field(
        ...,
        description="Binary verdict on the candidate solution: PASS if correct and safe, FAIL otherwise.",
    )
    issues: list[str] = Field(
        default_factory=list,
        description="List of specific functional defects, edge-case failures, or security vulnerabilities. Empty list if PASS.",
    )
    reasoning: str = Field(
        ...,
        min_length=1,
        description="Concise technical justification supporting the verdict.",
    )

    @classmethod
    def json_schema_for_llm(cls) -> dict[str, Any]:
        """Restituisce lo schema JSON da passare a vLLM / OpenAI response_format."""
        return cls.model_json_schema()


class AgentTurnRecord(BaseModel):
    """Singola invocazione di un agente in un round specifico, con telemetria."""

    model_config = ConfigDict(extra="forbid")

    agent_id: str = Field(..., min_length=1)
    role: str = Field(..., min_length=1)
    model_id: str = Field(..., min_length=1)
    round_idx: int = Field(..., ge=1)

    verdict: Verdict | None = Field(
        default=None, description="None se il parsing dell'output LLM e fallito."
    )
    issues: list[str] = Field(default_factory=list)
    reasoning: str = Field(default="")

    parse_ok: bool = Field(default=True)
    parse_error: str | None = Field(default=None)
    raw_response: str = Field(default="")
    reasoning_content: str | None = Field(
        default=None,
        description="Eventuale trace di pensiero separata (modelli thinking/reasoning).",
    )

    prompt_hash: str = Field(default="", description="SHA-256 del system prompt usato.")
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    latency_s: float = Field(default=0.0, ge=0.0)


class RoundSummary(BaseModel):
    """Stato aggregato di un singolo round (traccia i verdetti e il raggiungimento del consenso)."""

    model_config = ConfigDict(extra="forbid")

    round_idx: int = Field(..., ge=1)
    verdicts_by_agent: dict[str, Verdict | None] = Field(default_factory=dict)
    consensus_reached: bool = Field(default=False)


class RunRecord(BaseModel):
    """Record finale salvato riga per riga nel file JSONL di una run."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(..., min_length=1)
    config_id: str = Field(..., min_length=1)
    task_id: str = Field(..., min_length=1)
    benchmark: BenchmarkName

    final_verdict: Verdict | None = Field(
        default=None,
        description="Verdetto aggregato finale dell'oracolo (None se non risolvibile).",
    )
    stop_reason: StopReason
    rounds_executed: int = Field(..., ge=1)
    aggregator_used: str = Field(..., min_length=1)

    round_summaries: list[RoundSummary] = Field(default_factory=list)
    turns: list[AgentTurnRecord] = Field(default_factory=list)
    judge_turn: AgentTurnRecord | None = Field(
        default=None, description="Popolato solo se l'aggregazione usa un agente Judge."
    )

    total_latency_s: float = Field(default=0.0, ge=0.0)
    total_prompt_tokens: int = Field(default=0, ge=0)
    total_completion_tokens: int = Field(default=0, ge=0)
    timestamp_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict[str, Any] = Field(default_factory=dict)