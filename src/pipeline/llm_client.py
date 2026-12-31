from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, Literal

from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI, BadRequestError
from pydantic import BaseModel, ConfigDict, Field

from src.pipeline.config import ModelConfig
from src.pipeline.prompt_builder import BuiltPrompt
from src.pipeline.schemas import StageName

TokenSplitSource = Literal["vllm_usage", "tokenizer", "unavailable"]


class RawLLMResponse(BaseModel):
    """Normalized raw output and mandatory telemetry of a single LLM call."""

    model_config = ConfigDict(extra="forbid")

    raw_thinking: str | None = Field(default=None)
    raw_content: str = Field(default="")
    finish_reason: str | None = Field(default=None)

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    thinking_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    token_split_source: TokenSplitSource = Field(default="unavailable")
    latency_s: float = Field(default=0.0, ge=0.0)

    seed: int = Field(default=33)
    used_json_mode: bool = Field(default=True)
    transport_error: str | None = Field(default=None)


def split_thinking_and_content(
    content: str | None,
    reasoning_content: str | None,
    delimiters: list[str],
) -> tuple[str | None, str]:
    """
    Separate internal reasoning from final content.
    1. Prefer native API field (reasoning_content / reasoning) when present.
    2. Otherwise extract using model-specific tags ([THINK], <think>, <|think|>).
    3. If an opening tag exists without a closing tag (e.g., truncated by max_tokens),
       isolate the unfinished trace in raw_thinking and return empty raw_content.
    """
    clean_content = content or ""
    if reasoning_content is not None and reasoning_content.strip():
        return reasoning_content.strip(), clean_content.strip()

    if len(delimiters) != 2 or not clean_content:
        return None, clean_content.strip()

    open_tag, close_tag = delimiters[0], delimiters[1]
    start_idx = clean_content.find(open_tag)
    end_idx = clean_content.find(close_tag)

    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
        thinking = clean_content[start_idx + len(open_tag) : end_idx].strip()
        after = clean_content[end_idx + len(close_tag) :].strip()
        before = clean_content[:start_idx].strip()
        remainder = f"{before}\n{after}".strip() if (before and after) else (after or before)
        return (thinking or None), remainder

    if start_idx != -1 and end_idx == -1:
        # Truncated mid-thinking: never leak reasoning into content
        thinking = clean_content[start_idx + len(open_tag) :].strip()
        return (thinking or None), ""

    if start_idx == -1 and end_idx != -1:
        # Opening tag injected by chat template, only closing tag appears in completion
        thinking = clean_content[:end_idx].strip()
        after = clean_content[end_idx + len(close_tag) :].strip()
        return (thinking or None), after

    return None, clean_content.strip()


def _extract_reasoning_field(message: Any) -> str | None:
    """Read reasoning_content or reasoning across OpenAI/vLLM SDK versions."""
    for attr in ("reasoning_content", "reasoning"):
        val = getattr(message, attr, None)
        if isinstance(val, str) and val.strip():
            return val
    extra = getattr(message, "model_extra", None)
    if isinstance(extra, dict):
        for key in ("reasoning_content", "reasoning"):
            val = extra.get(key)
            if isinstance(val, str) and val.strip():
                return val
    return None


def _extract_token_usage(
    usage: Any,
) -> tuple[int, int, int | None, int | None, int, TokenSplitSource]:
    """
    Return (prompt_tokens, completion_tokens, thinking_tokens, output_tokens, total_tokens, split_source).
    Never fabricates 0 when vLLM omits reasoning_tokens: leaves thinking_tokens/output_tokens as None
    and marks token_split_source='unavailable' while preserving raw completion_tokens for exact
    offline/tokenizer recovery.
    """
    if usage is None:
        return 0, 0, None, None, 0, "unavailable"

    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    total_tokens = int(getattr(usage, "total_tokens", 0) or (prompt_tokens + completion_tokens))

    rt: Any = None
    details = getattr(usage, "completion_tokens_details", None)
    if details is not None:
        rt = (
            details.get("reasoning_tokens")
            if isinstance(details, dict)
            else getattr(details, "reasoning_tokens", None)
        )

    if isinstance(rt, int) and not isinstance(rt, bool) and rt >= 0:
        thinking_tokens = rt
        output_tokens = max(0, completion_tokens - thinking_tokens)
        return (
            prompt_tokens,
            completion_tokens,
            thinking_tokens,
            output_tokens,
            total_tokens,
            "vllm_usage",
        )

    return prompt_tokens, completion_tokens, None, None, total_tokens, "unavailable"


class BaseLLMClient(ABC):
    """Unified async interface for real vLLM inference and deterministic local mocking."""

    @abstractmethod
    async def generate(
        self,
        model_cfg: ModelConfig,
        built_prompt: BuiltPrompt,
        stage: StageName,
        json_schema: dict[str, Any] | None = None,
        seed: int | None = None,
        force_free_generation: bool = False,
    ) -> RawLLMResponse:
        """Execute a single stateless chat completion call."""

    async def aclose(self) -> None:
        """Release underlying HTTP pools if any."""


class VLLMClient(BaseLLMClient):
    """
    Async OpenAI-compatible client for vLLM (continuous batching).
    Caches one AsyncOpenAI client per endpoint and enforces per-model max_concurrency.
    """

    def __init__(self, network_retries: int = 2, backoff_base_s: float = 1.5) -> None:
        self._network_retries = max(0, network_retries)
        self._backoff_base_s = backoff_base_s
        self._clients: dict[tuple[str, str], AsyncOpenAI] = {}
        self._semaphores: dict[str, asyncio.Semaphore] = {}

    def _get_client(self, model_cfg: ModelConfig) -> AsyncOpenAI:
        api_key = os.getenv(model_cfg.api_key_env, "EMPTY") or "EMPTY"
        key = (model_cfg.base_url, api_key)
        if key not in self._clients:
            self._clients[key] = AsyncOpenAI(
                base_url=model_cfg.base_url,
                api_key=api_key,
                timeout=model_cfg.timeout_s,
                max_retries=0,  # Explicit controlled retry handling below
            )
        return self._clients[key]

    def _get_semaphore(self, model_cfg: ModelConfig) -> asyncio.Semaphore:
        sem_key = f"{model_cfg.base_url}::{model_cfg.model_name}"
        if sem_key not in self._semaphores:
            self._semaphores[sem_key] = asyncio.Semaphore(model_cfg.max_concurrency)
        return self._semaphores[sem_key]

    def _build_request_kwargs(
        self,
        model_cfg: ModelConfig,
        built_prompt: BuiltPrompt,
        stage: StageName,
        json_schema: dict[str, Any] | None,
        effective_seed: int,
        use_json_mode: bool,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": model_cfg.model_name,
            "messages": built_prompt.messages,
            "temperature": model_cfg.temperature,
            "top_p": model_cfg.top_p,
            "max_tokens": model_cfg.max_tokens,
            "seed": effective_seed,
        }

        if use_json_mode and json_schema is not None:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": f"oracle_{stage.value}",
                    "schema": json_schema,
                    "strict": True,
                },
            }

        if model_cfg.enable_thinking:
            kwargs["extra_body"] = {
                "chat_template_kwargs": {"enable_thinking": True},
            }

        return kwargs

    async def _send_with_network_retries(
        self,
        client: AsyncOpenAI,
        request_kwargs: dict[str, Any],
    ) -> Any:
        last_exc: Exception | None = None
        for attempt in range(self._network_retries + 1):
            try:
                return await client.chat.completions.create(**request_kwargs)
            except (APIConnectionError, APITimeoutError) as exc:
                last_exc = exc
            except APIStatusError as exc:
                # Retry transient 5xx / 429 only; propagate 4xx (e.g. BadRequestError) immediately
                if exc.status_code not in (429, 500, 502, 503, 504):
                    raise
                last_exc = exc
            if attempt < self._network_retries:
                await asyncio.sleep(self._backoff_base_s * (2**attempt))
        assert last_exc is not None
        raise last_exc

    async def generate(
        self,
        model_cfg: ModelConfig,
        built_prompt: BuiltPrompt,
        stage: StageName,
        json_schema: dict[str, Any] | None = None,
        seed: int | None = None,
        force_free_generation: bool = False,
    ) -> RawLLMResponse:
        effective_seed = model_cfg.seed if seed is None else seed
        use_json_mode = (
            model_cfg.use_json_mode
            and json_schema is not None
            and not force_free_generation
        )

        client = self._get_client(model_cfg)
        sem = self._get_semaphore(model_cfg)

        async with sem:
            t0 = time.perf_counter()
            try:
                kwargs = self._build_request_kwargs(
                    model_cfg=model_cfg,
                    built_prompt=built_prompt,
                    stage=stage,
                    json_schema=json_schema,
                    effective_seed=effective_seed,
                    use_json_mode=use_json_mode,
                )
                try:
                    response = await self._send_with_network_retries(client, kwargs)
                except BadRequestError:
                    if not (use_json_mode and model_cfg.allow_json_fallback):
                        raise
                    # Automatic fallback to free generation if server rejects json_schema
                    use_json_mode = False
                    kwargs.pop("response_format", None)
                    response = await self._send_with_network_retries(client, kwargs)
            except Exception as exc:
                return RawLLMResponse(
                    raw_thinking=None,
                    raw_content="",
                    finish_reason="error",
                    latency_s=round(time.perf_counter() - t0, 4),
                    seed=effective_seed,
                    used_json_mode=use_json_mode,
                    transport_error=f"{type(exc).__name__}: {exc}",
                )

            latency_s = round(time.perf_counter() - t0, 4)

        choice = response.choices[0]
        message = choice.message
        finish_reason = choice.finish_reason

        raw_thinking, raw_content = split_thinking_and_content(
            content=getattr(message, "content", None),
            reasoning_content=_extract_reasoning_field(message),
            delimiters=model_cfg.thinking_delimiters,
        )
        (
            prompt_tok,
            completion_tok,
            thinking_tok,
            output_tok,
            total_tok,
            split_source,
        ) = _extract_token_usage(getattr(response, "usage", None))

        return RawLLMResponse(
            raw_thinking=raw_thinking,
            raw_content=raw_content,
            finish_reason=finish_reason,
            prompt_tokens=prompt_tok,
            completion_tokens=completion_tok,
            thinking_tokens=thinking_tok,
            output_tokens=output_tok,
            total_tokens=total_tok,
            token_split_source=split_source,
            latency_s=latency_s,
            seed=effective_seed,
            used_json_mode=use_json_mode,
        )

    async def aclose(self) -> None:
        for client in self._clients.values():
            await client.close()
        self._clients.clear()


MockResponseHandler = Callable[[ModelConfig, BuiltPrompt, StageName, int], RawLLMResponse]


class MockLLMClient(BaseLLMClient):
    """
    Deterministic offline client for local PC development and pytest.
    Supports either built-in valid stage payloads or a custom handler for edge-case tests
    (disagreements, malformed JSON retries, Systemic Withdraw, truncated thinking).
    """

    def __init__(self, handler: MockResponseHandler | None = None) -> None:
        self._handler = handler
        self.call_count: int = 0

    @staticmethod
    def _deterministic_verdict(model_name: str, prompt_hash: str, seed: int) -> str:
        digest = hashlib.sha256(f"{model_name}|{prompt_hash}|{seed}".encode("utf-8")).digest()
        return "FAIL" if (digest[0] % 2 == 1) else "PASS"

    def _default_payload(
        self,
        model_cfg: ModelConfig,
        built_prompt: BuiltPrompt,
        stage: StageName,
        effective_seed: int,
    ) -> dict[str, Any]:
        verdict = self._deterministic_verdict(
            model_cfg.model_name, built_prompt.prompt_hash, effective_seed
        )

        if stage in (StageName.ROUND_0, StageName.STANDALONE_AUDITOR):
            evidences = (
                [
                    {
                        "category": "edge_case",
                        "rationale": "Candidate fails on empty input boundary.",
                        "suspicious_input": "[]",
                    }
                ]
                if verdict == "FAIL"
                else []
            )
            return {
                "analysis": {
                    "functionality": "Core logic inspected against specification.",
                    "edge_cases": "Checked empty and boundary inputs.",
                    "security": "No unsafe sink detected.",
                },
                "evidences": evidences,
                "verdict": verdict,
            }

        if stage in (StageName.DEBATE_R1, StageName.DEBATE_R2, StageName.DEBATE_R3):
            active_ids = built_prompt.ordered_evidence_ids or ["E1"]
            action = "Agree" if verdict == "FAIL" else "Disagree"
            assessments = [
                {
                    "evidence_id": eid,
                    "action": action,
                    "rationale": f"Mock assessment ({action}) for {eid}.",
                }
                for eid in active_ids
            ]
            return {
                "evidence_assessments": assessments,
                "new_evidences": [],
                "verdict": verdict,
            }

        # Stage 4: Code Auditor
        active_ids = built_prompt.ordered_evidence_ids or ["E1"]
        outcome = "confirmed" if verdict == "FAIL" else "refuted"
        traces = [
            {
                "evidence_id": eid,
                "suspicious_input": "[]",
                "symbolic_trace": f"Step 1: enter function with []. Step 2: {outcome}.",
                "outcome": outcome,
            }
            for eid in active_ids
        ]
        return {
            "dry_run_traces": traces,
            "final_rationale": f"Targeted dry-run concluded with verdict {verdict}.",
            "verdict": verdict,
        }

    async def generate(
        self,
        model_cfg: ModelConfig,
        built_prompt: BuiltPrompt,
        stage: StageName,
        json_schema: dict[str, Any] | None = None,
        seed: int | None = None,
        force_free_generation: bool = False,
    ) -> RawLLMResponse:
        self.call_count += 1
        effective_seed = model_cfg.seed if seed is None else seed

        if self._handler is not None:
            return self._handler(model_cfg, built_prompt, stage, effective_seed)

        payload = self._default_payload(model_cfg, built_prompt, stage, effective_seed)
        open_tag, close_tag = model_cfg.thinking_delimiters
        simulated_raw = (
            f"{open_tag}Mock reasoning for {model_cfg.model_name} at {stage.value}.{close_tag}\n"
            f"{json.dumps(payload, ensure_ascii=False)}"
        )
        raw_thinking, raw_content = split_thinking_and_content(
            content=simulated_raw,
            reasoning_content=None,
            delimiters=model_cfg.thinking_delimiters,
        )

        return RawLLMResponse(
            raw_thinking=raw_thinking,
            raw_content=raw_content,
            finish_reason="stop",
            prompt_tokens=120,
            completion_tokens=100,
            thinking_tokens=30,
            output_tokens=70,
            total_tokens=220,
            token_split_source="vllm_usage",
            latency_s=0.005,
            seed=effective_seed,
            used_json_mode=(model_cfg.use_json_mode and not force_free_generation),
        )