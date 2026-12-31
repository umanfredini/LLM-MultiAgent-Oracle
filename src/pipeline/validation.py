from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from src.pipeline.config import ModelConfig
from src.pipeline.llm_client import BaseLLMClient, RawLLMResponse
from src.pipeline.prompt_builder import BuiltPrompt
from src.pipeline.schemas import (
    CodeAuditorOutput,
    DebateRoundOutput,
    FailedAttemptRecord,
    ModelCallRecord,
    Round0Output,
    StageName,
    Verdict,
)

StageOutputModel = Round0Output | DebateRoundOutput | CodeAuditorOutput
ValidationErrorStage = Literal["check1_json", "check2_schema", "check3_fail_constraint"]

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", flags=re.IGNORECASE)

_STAGE_TO_SCHEMA: dict[StageName, type[StageOutputModel]] = {
    StageName.ROUND_0: Round0Output,
    StageName.STANDALONE_AUDITOR: Round0Output,
    StageName.DEBATE_R1: DebateRoundOutput,
    StageName.DEBATE_R2: DebateRoundOutput,
    StageName.DEBATE_R3: DebateRoundOutput,
    StageName.CODE_AUDITOR: CodeAuditorOutput,
}


class ValidationResult(BaseModel):
    """Outcome of the 3 minimum structural checks (v2.1 Spec Sec. 3)."""

    model_config = ConfigDict(extra="forbid")

    ok: bool
    parsed_payload: dict[str, Any] | None = None
    verdict: Verdict | None = None
    error_stage: ValidationErrorStage | None = None
    error_message: str | None = None


def get_schema_for_stage(stage: StageName) -> type[StageOutputModel]:
    """Return the Pydantic output contract corresponding to the given pipeline stage."""
    if stage not in _STAGE_TO_SCHEMA:
        raise ValueError(f"Stage '{stage.value}' does not have an LLM output schema.")
    return _STAGE_TO_SCHEMA[stage]


def _extract_balanced_objects(text: str) -> list[str]:
    """Scan top-level balanced {...} substrings while respecting JSON string literals inside objects."""
    candidates: list[str] = []
    depth = 0
    start: int | None = None
    in_string = False
    escape = False

    for idx, ch in enumerate(text):
        if depth == 0:
            if ch == "{":
                start = idx
                depth = 1
                in_string = False
                escape = False
            continue

        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start is not None:
                candidates.append(text[start : idx + 1])
                start = None

    return candidates


def extract_json_object(raw_content: str) -> tuple[dict[str, Any] | None, str | None]:
    """
    Check 1 — Syntactically valid JSON object.
    1. Direct json.loads (standard JSON mode output).
    2. Markdown fenced blocks (fallback / free generation).
    3. Balanced top-level {...} scan from last to first (ignores prose before final JSON).
    """
    text = (raw_content or "").strip()
    if not text:
        return None, "Empty raw_content (possible thinking truncation or empty generation)."

    # 1. Direct parse
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed, None
        return None, f"Top-level JSON must be an object, got {type(parsed).__name__}."
    except json.JSONDecodeError as direct_err:
        first_error = f"JSONDecodeError: {direct_err}"

    # 2. Markdown code fences (try last block first)
    for block in reversed(_FENCED_JSON_RE.findall(text)):
        block_clean = block.strip()
        if not block_clean:
            continue
        try:
            parsed = json.loads(block_clean)
            if isinstance(parsed, dict):
                return parsed, None
        except json.JSONDecodeError:
            continue

    # 3. Balanced top-level {...} objects (try last candidate first)
    for candidate in reversed(_extract_balanced_objects(text)):
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed, None
        except json.JSONDecodeError:
            continue

    return None, first_error


def _classify_pydantic_error(exc: ValidationError) -> tuple[ValidationErrorStage, str]:
    """Distinguish Check 3 (FAIL structural constraint) from Check 2 (schema/fields/enums)."""
    errors = exc.errors()
    for err in errors:
        msg = str(err.get("msg", ""))
        if "structural check failed" in msg:
            return "check3_fail_constraint", msg

    compact = "; ".join(
        f"{'.'.join(str(p) for p in err.get('loc', ())) or '<root>'}: {err.get('msg', '')}"
        for err in errors
    )
    return "check2_schema", compact


def validate_stage_output(raw_content: str, stage: StageName) -> ValidationResult:
    """
    Execute the 3 minimum structural checks (v2.1 Spec Sec. 3):
    1. Syntactically valid JSON object;
    2. All mandatory fields present with valid types/enums (no extra fields);
    3. Stage-specific structural constraint on verdict == 'FAIL'.
    No extra semantic checks (e.g., hallucinated IDs or cross-turn consistency).
    """
    data, json_err = extract_json_object(raw_content)
    if json_err is not None or data is None:
        return ValidationResult(
            ok=False,
            error_stage="check1_json",
            error_message=json_err or "Invalid JSON.",
        )

    schema_cls = get_schema_for_stage(stage)
    try:
        validated = schema_cls.model_validate(data)
    except ValidationError as exc:
        err_stage, err_msg = _classify_pydantic_error(exc)
        return ValidationResult(
            ok=False,
            error_stage=err_stage,
            error_message=err_msg,
        )

    return ValidationResult(
        ok=True,
        parsed_payload=validated.model_dump(mode="json"),
        verdict=Verdict(validated.verdict),
    )


def _to_failed_attempt(
    attempt_idx: int,
    raw: RawLLMResponse,
    error_message: str,
) -> FailedAttemptRecord:
    return FailedAttemptRecord(
        attempt_idx=attempt_idx,
        seed=raw.seed,
        validation_error=error_message,
        finish_reason=raw.finish_reason,
        prompt_tokens=raw.prompt_tokens,
        completion_tokens=raw.completion_tokens,
        thinking_tokens=raw.thinking_tokens,
        output_tokens=raw.output_tokens,
        total_tokens=raw.total_tokens,
        token_split_source=raw.token_split_source,
        latency_s=raw.latency_s,
        used_json_mode=raw.used_json_mode,
        raw_thinking=raw.raw_thinking,
        raw_content=raw.raw_content,
    )


def _build_call_record(
    judge_id: str,
    model_cfg: ModelConfig,
    stage: StageName,
    round_idx: int,
    built_prompt: BuiltPrompt,
    raw: RawLLMResponse,
    retry_count: int,
    failed_attempts: list[FailedAttemptRecord],
    verdict: Verdict | None,
    parsed_payload: dict[str, Any] | None,
    is_withdraw: bool,
    validation_error: str | None,
) -> ModelCallRecord:
    return ModelCallRecord(
        judge_id=judge_id,
        model_name=model_cfg.model_name,
        stage=stage,
        round_idx=round_idx,
        verdict=verdict,
        is_withdraw=is_withdraw,
        validation_error=validation_error,
        prompt_tokens=raw.prompt_tokens,
        completion_tokens=raw.completion_tokens,
        thinking_tokens=raw.thinking_tokens,
        output_tokens=raw.output_tokens,
        total_tokens=raw.total_tokens,
        token_split_source=raw.token_split_source,
        latency_s=raw.latency_s,
        finish_reason=raw.finish_reason,
        raw_thinking=raw.raw_thinking,
        raw_content=raw.raw_content,
        parsed_payload=parsed_payload,
        seed=raw.seed,
        retry_count=retry_count,
        used_json_mode=raw.used_json_mode,
        prompt_hash=built_prompt.prompt_hash,
        failed_attempts=failed_attempts,
    )


async def call_and_validate(
    client: BaseLLMClient,
    model_cfg: ModelConfig,
    judge_id: str,
    built_prompt: BuiltPrompt,
    stage: StageName,
    round_idx: int,
    force_free_generation: bool = False,
    retry_seed_step: int = 0,
) -> ModelCallRecord:
    """
    Invoke the LLM with retries (default: fixed seed=model_cfg.seed, NO diagnostic feedback).
    Set retry_seed_step=1 if smoke tests show identical outputs on repeated seed.
    If any of the 3 structural checks (or transport) still fails after max_retries (default 2),
    records Systemic Withdraw (verdict=None, is_withdraw=True) with attempts 0..max_retries-1
    stored in failed_attempts and the final attempt in the main record fields.
    """
    schema_cls = get_schema_for_stage(stage)
    json_schema = schema_cls.json_schema_for_llm()
    base_seed = model_cfg.seed
    max_retries = model_cfg.max_retries

    failed_attempts: list[FailedAttemptRecord] = []
    last_raw: RawLLMResponse | None = None
    last_error = "Unknown validation error."

    for retry_idx in range(max_retries + 1):
        attempt_seed = base_seed + (retry_idx * retry_seed_step)
        raw = await client.generate(
            model_cfg=model_cfg,
            built_prompt=built_prompt,
            stage=stage,
            json_schema=json_schema,
            seed=attempt_seed,
            force_free_generation=force_free_generation,
        )
        last_raw = raw

        if raw.transport_error is not None:
            last_error = f"[transport_error] {raw.transport_error}"
        else:
            val = validate_stage_output(raw.raw_content, stage)
            if val.ok:
                return _build_call_record(
                    judge_id=judge_id,
                    model_cfg=model_cfg,
                    stage=stage,
                    round_idx=round_idx,
                    built_prompt=built_prompt,
                    raw=raw,
                    retry_count=retry_idx,
                    failed_attempts=failed_attempts,
                    verdict=val.verdict,
                    parsed_payload=val.parsed_payload,
                    is_withdraw=False,
                    validation_error=None,
                )
            last_error = f"[{val.error_stage}] {val.error_message}"

        if retry_idx < max_retries:
            failed_attempts.append(_to_failed_attempt(retry_idx, raw, last_error))

    assert last_raw is not None
    return _build_call_record(
        judge_id=judge_id,
        model_cfg=model_cfg,
        stage=stage,
        round_idx=round_idx,
        built_prompt=built_prompt,
        raw=last_raw,
        retry_count=max_retries,
        failed_attempts=failed_attempts,
        verdict=None,
        parsed_payload=None,
        is_withdraw=True,
        validation_error=last_error,
    )