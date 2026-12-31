from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from src.pipeline.config import ModelConfig, PromptTemplatesConfig
from src.pipeline.schemas import EvidenceState, ManifestTask, TurnArgument

_REQUIRED_PLACEHOLDERS: dict[str, tuple[str, ...]] = {
    "round0": ("{{SPECIFICATION}}", "{{CANDIDATE_CODE}}"),
    "debate": ("{{SPECIFICATION}}", "{{CANDIDATE_CODE}}", "{{ACTIVE_EVIDENCES}}"),
    "auditor": ("{{SPECIFICATION}}", "{{CANDIDATE_CODE}}", "{{ACTIVE_EVIDENCES}}"),
}


class BuiltPrompt(BaseModel):
    """Chat messages ready for OpenAI/vLLM API with reproducible hash and evidence order."""

    model_config = ConfigDict(extra="forbid")

    messages: list[dict[str, Any]] = Field(..., min_length=1)
    prompt_hash: str = Field(..., min_length=64, max_length=64)
    ordered_evidence_ids: list[str] = Field(default_factory=list)
    system_prompt_used: str | list[dict[str, str]] | None = Field(default=None)


def _derive_seed(base_seed: int, *parts: str | int) -> int:
    """Derive a deterministic integer seed independent of PYTHONHASHSEED."""
    raw = "|".join([str(base_seed), *(str(p) for p in parts)]).encode("utf-8")
    digest = hashlib.sha256(raw).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def _hash_messages(messages: list[dict[str, Any]]) -> str:
    serialized = json.dumps(messages, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _render_template(template: str, replacements: dict[str, str]) -> str:
    """Brace-safe substitution (safe when candidate code contains curly braces)."""
    rendered = template
    for placeholder, value in replacements.items():
        rendered = rendered.replace(placeholder, value)
    return rendered


def _anon_label(idx: int) -> str:
    """Progressive anonymous label: Judge A, Judge B, ..."""
    letter = chr(ord("A") + (idx % 26))
    suffix = "" if idx < 26 else str(idx // 26)
    return f"Judge {letter}{suffix}"


def _format_system_content(raw_text: str) -> str | list[dict[str, str]] | None:
    """
    Format native reasoning system trigger.
    For Mistral SYSTEM_PROMPT.txt containing [THINK]...[/THINK], splits into official
    structured content chunks so vLLM (--tokenizer_mode mistral) encodes special tokens.
    """
    text = raw_text.strip()
    if not text:
        return None

    idx_begin = text.find("[THINK]")
    idx_end = text.find("[/THINK]")
    if idx_begin != -1 and idx_end != -1 and idx_end > idx_begin:
        return [
            {"type": "text", "text": text[:idx_begin]},
            {
                "type": "thinking",
                "thinking": text[idx_begin + len("[THINK]") : idx_end],
            },
            {"type": "text", "text": text[idx_end + len("[/THINK]") :]},
        ]
    return text


class PromptBuilder:
    """Builds v2.1 prompts enforcing system/user split, anonymization, and seed-33 permutation."""

    def __init__(
        self,
        templates_config: PromptTemplatesConfig,
        base_dir: str | Path = ".",
    ) -> None:
        self._base_dir = Path(base_dir)
        self._templates: dict[str, str] = {}
        self._system_file_cache: dict[Path, str] = {}

        paths = {
            "round0": templates_config.round0,
            "debate": templates_config.debate,
            "auditor": templates_config.auditor,
        }
        for key, rel_path in paths.items():
            text = self._read_text_file(rel_path)
            missing = [ph for ph in _REQUIRED_PLACEHOLDERS[key] if ph not in text]
            if missing:
                raise ValueError(
                    f"Template '{key}' ({rel_path}) is missing required placeholders: {missing}"
                )
            self._templates[key] = text

    def _resolve_path(self, path_str: str) -> Path:
        p = Path(path_str)
        return p if p.is_absolute() else self._base_dir / p

    def _read_text_file(self, path_str: str) -> str:
        resolved = self._resolve_path(path_str)
        if not resolved.exists():
            raise FileNotFoundError(f"Prompt file not found: {resolved}")
        return resolved.read_text(encoding="utf-8")

    def resolve_system_trigger(self, model_cfg: ModelConfig) -> str | list[dict[str, str]] | None:
        """Return the native reasoning trigger for the system channel, or None if empty."""
        if model_cfg.system_prompt_file is not None:
            resolved = self._resolve_path(model_cfg.system_prompt_file)
            if resolved not in self._system_file_cache:
                if not resolved.exists():
                    raise FileNotFoundError(
                        f"System trigger file not found for '{model_cfg.model_name}': {resolved}"
                    )
                self._system_file_cache[resolved] = resolved.read_text(encoding="utf-8")
            return _format_system_content(self._system_file_cache[resolved])

        if model_cfg.system_prompt_text is not None:
            return _format_system_content(model_cfg.system_prompt_text)

        return None

    def _assemble_messages(
        self,
        user_content: str,
        model_cfg: ModelConfig,
        ordered_evidence_ids: list[str] | None = None,
    ) -> BuiltPrompt:
        sys_trigger = self.resolve_system_trigger(model_cfg)
        messages: list[dict[str, Any]] = []
        if sys_trigger is not None:
            messages.append({"role": "system", "content": sys_trigger})
        messages.append({"role": "user", "content": user_content})

        return BuiltPrompt(
            messages=messages,
            prompt_hash=_hash_messages(messages),
            ordered_evidence_ids=ordered_evidence_ids or [],
            system_prompt_used=sys_trigger,
        )

    def _select_and_permute_active(
        self,
        evidences: list[EvidenceState],
        task_id: str,
        scope_tag: str,
        permutation_seed: int,
    ) -> tuple[list[EvidenceState], random.Random]:
        active = [e for e in evidences if e.active]
        active.sort(key=lambda e: e.evidence_id)
        rng = random.Random(_derive_seed(permutation_seed, task_id, scope_tag))
        rng.shuffle(active)
        return active, rng

    @staticmethod
    def _format_evidences_block(
        ordered_evidences: list[EvidenceState],
        rng: random.Random,
        target_round_idx: int | None,
    ) -> str:
        """
        Format active evidences anonymously with arguments strictly from target_round_idx
        (immediately preceding round in Stage 3, or latest round in Stage 4).
        Never exposes source_judge_id, model names, verdicts, or raw_thinking.
        """
        if not ordered_evidences:
            return "(No active evidences.)"

        blocks: list[str] = []
        for ev in ordered_evidences:
            if target_round_idx is not None:
                selected_args: list[TurnArgument] = [
                    a for a in ev.argument_history if a.round_idx == target_round_idx
                ]
            else:
                if ev.argument_history:
                    latest_round = max(a.round_idx for a in ev.argument_history)
                    selected_args = [
                        a for a in ev.argument_history if a.round_idx == latest_round
                    ]
                else:
                    selected_args = []

            selected_args = sorted(
                selected_args,
                key=lambda a: (a.action, a.rationale, a.source_judge_id),
            )
            rng.shuffle(selected_args)

            lines = [
                f"### Evidence {ev.evidence_id}",
                f"- Category: {ev.category}",
                f"- Suspicious input: {ev.suspicious_input}",
                "- Arguments from previous round:",
            ]

            if selected_args:
                for idx, arg in enumerate(selected_args):
                    lines.append(f"  - {_anon_label(idx)} [{arg.action}]: {arg.rationale}")
            else:
                lines.append(f"  - {_anon_label(0)} [Proposal]: {ev.original_rationale}")

            blocks.append("\n".join(lines))

        return "\n\n".join(blocks)

    def build_round0(self, task: ManifestTask, model_cfg: ModelConfig) -> BuiltPrompt:
        """Build the unified zero-shot Round 0 prompt (8B Judges and Standalone Code Auditor)."""
        user_content = _render_template(
            self._templates["round0"],
            {
                "{{SPECIFICATION}}": task.specification,
                "{{CANDIDATE_CODE}}": task.candidate_code,
            },
        )
        return self._assemble_messages(user_content=user_content, model_cfg=model_cfg)

    def build_debate(
        self,
        task: ManifestTask,
        model_cfg: ModelConfig,
        evidences: list[EvidenceState],
        round_idx: int,
        permutation_seed: int = 33,
    ) -> BuiltPrompt:
        """Build Stage 3 prompt (r in {1, 2, 3}) with active evidences and round r-1 arguments only."""
        if round_idx < 1 or round_idx > 3:
            raise ValueError(f"Stage 3 round_idx must be in {{1, 2, 3}}, got: {round_idx}")

        ordered, rng = self._select_and_permute_active(
            evidences=evidences,
            task_id=task.task_id,
            scope_tag=f"debate_r{round_idx}",
            permutation_seed=permutation_seed,
        )
        evidences_block = self._format_evidences_block(
            ordered_evidences=ordered,
            rng=rng,
            target_round_idx=round_idx - 1,
        )
        user_content = _render_template(
            self._templates["debate"],
            {
                "{{SPECIFICATION}}": task.specification,
                "{{CANDIDATE_CODE}}": task.candidate_code,
                "{{ACTIVE_EVIDENCES}}": evidences_block,
            },
        )
        return self._assemble_messages(
            user_content=user_content,
            model_cfg=model_cfg,
            ordered_evidence_ids=[e.evidence_id for e in ordered],
        )

    def build_auditor(
        self,
        task: ManifestTask,
        model_cfg: ModelConfig,
        evidences: list[EvidenceState],
        source_round_idx: int | None = None,
        permutation_seed: int = 33,
    ) -> BuiltPrompt:
        """
        Build Stage 4 prompt (Code Auditor — Targeted Dry-Run).
        Passes only active evidences with latest anonymized arguments (no verdicts).
        """
        ordered, rng = self._select_and_permute_active(
            evidences=evidences,
            task_id=task.task_id,
            scope_tag="stage4_auditor",
            permutation_seed=permutation_seed,
        )
        evidences_block = self._format_evidences_block(
            ordered_evidences=ordered,
            rng=rng,
            target_round_idx=source_round_idx,
        )
        user_content = _render_template(
            self._templates["auditor"],
            {
                "{{SPECIFICATION}}": task.specification,
                "{{CANDIDATE_CODE}}": task.candidate_code,
                "{{ACTIVE_EVIDENCES}}": evidences_block,
            },
        )
        return self._assemble_messages(
            user_content=user_content,
            model_cfg=model_cfg,
            ordered_evidence_ids=[e.evidence_id for e in ordered],
        )