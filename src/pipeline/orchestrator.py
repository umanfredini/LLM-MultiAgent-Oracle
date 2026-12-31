from __future__ import annotations

import asyncio
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from src.pipeline.config import LoadedExperiment, RunMode
from src.pipeline.llm_client import BaseLLMClient
from src.pipeline.prompt_builder import BuiltPrompt, PromptBuilder
from src.pipeline.schemas import (
    DebateRoundSnapshot,
    EvidenceState,
    ManifestTask,
    ModelCallRecord,
    Stage2Snapshot,
    StageName,
    StopReason,
    TaskRunRecord,
    TurnArgument,
    Verdict,
)
from src.pipeline.validation import call_and_validate

_DEBATE_STAGE_BY_ROUND: dict[int, StageName] = {
    1: StageName.DEBATE_R1,
    2: StageName.DEBATE_R2,
    3: StageName.DEBATE_R3,
}

_ROUND_BY_DEBATE_STAGE: dict[StageName, int] = {
    stage: r for r, stage in _DEBATE_STAGE_BY_ROUND.items()
}


class StageExecutionSummary(BaseModel):
    """Compact summary returned after executing a single (stage, model_key) batch."""

    model_config = ConfigDict(extra="forbid")

    stage: StageName
    model_key: str
    total_tasks: int = Field(default=0, ge=0)
    eligible_tasks: int = Field(default=0, ge=0)
    processed_tasks: int = Field(default=0, ge=0)
    skipped_tasks: int = Field(default=0, ge=0)
    withdraw_count: int = Field(default=0, ge=0)
    finalized_tasks: int = Field(default=0, ge=0)


# ---------------------------------------------------------------------------
# Manifest & Resumable JSONL Checkpoint Utilities
# ---------------------------------------------------------------------------


def load_manifest(path: str | Path) -> list[ManifestTask]:
    """Load unified JSONL manifest into validated ManifestTask objects."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Manifest file not found: {file_path}")

    tasks: list[ManifestTask] = []
    with file_path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                tasks.append(ManifestTask.model_validate_json(line))
            except Exception as exc:
                raise ValueError(f"Invalid manifest row at {file_path}:{line_no}: {exc}") from exc
    return tasks


def load_checkpoint(path: str | Path) -> dict[str, TaskRunRecord]:
    """
    Load append-only JSONL checkpoint keeping the latest valid TaskRunRecord per task_id.
    Returns an empty dict if the file does not exist yet.
    """
    file_path = Path(path)
    if not file_path.exists():
        return {}

    records: dict[str, TaskRunRecord] = {}
    with file_path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = TaskRunRecord.model_validate_json(line)
                records[rec.task_id] = rec
            except Exception as exc:
                raise ValueError(
                    f"Corrupted checkpoint line at {file_path}:{line_no}: {exc}"
                ) from exc
    return records


def append_checkpoint_record(path: str | Path, record: TaskRunRecord) -> None:
    """Append a single TaskRunRecord snapshot as JSONL and flush immediately."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    record.timestamp_utc = datetime.now(timezone.utc)
    with file_path.open("a", encoding="utf-8") as f:
        f.write(record.model_dump_json() + "\n")
        f.flush()


def compact_checkpoint(path: str | Path) -> int:
    """
    Rewrite an append-only JSONL checkpoint atomically so it contains exactly
    one latest line per task_id. Returns the number of unique tasks written.
    """
    file_path = Path(path)
    latest = load_checkpoint(file_path)
    tmp_path = file_path.with_suffix(file_path.suffix + ".tmp")
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with tmp_path.open("w", encoding="utf-8") as f:
        for rec in latest.values():
            f.write(rec.model_dump_json() + "\n")
        f.flush()

    os.replace(tmp_path, file_path)
    return len(latest)


# ---------------------------------------------------------------------------
# 4-Stage Deterministic State Machine Orchestrator (v2.1)
# ---------------------------------------------------------------------------


class PipelineOrchestrator:
    """
    Deterministic 4-stage multi-agent oracle orchestrator (v2.1).
    Supports both single-model batch execution (1 model in VRAM at a time on RTX 4090)
    and full end-to-end execution, with incremental JSONL checkpointing and resume.
    """

    def __init__(
        self,
        bundle: LoadedExperiment,
        client: BaseLLMClient,
        prompt_builder: PromptBuilder | None = None,
        run_id: str | None = None,
        base_dir: str | Path = ".",
        retry_seed_step: int = 0,
        force_free_generation_models: set[str] | None = None,
    ) -> None:
        self.bundle = bundle
        self.experiment = bundle.experiment
        self.client = client
        self.prompt_builder = prompt_builder or PromptBuilder(
            self.experiment.prompts, base_dir=base_dir
        )
        self.run_id = run_id or f"{self.experiment.config_id}_{uuid4().hex[:8]}"
        self.retry_seed_step = retry_seed_step
        self.force_free_generation_models = set(force_free_generation_models or set())

    def _new_record(self, task: ManifestTask) -> TaskRunRecord:
        return TaskRunRecord(
            run_id=self.run_id,
            config_id=self.experiment.config_id,
            task_id=task.task_id,
            benchmark=task.benchmark,
            stop_reason=StopReason.IN_PROGRESS,
            metadata={"run_mode": self.experiment.run_mode.value},
        )

    def load_or_init_records(
        self,
        tasks: list[ManifestTask],
        output_path: str | Path | None = None,
    ) -> dict[str, TaskRunRecord]:
        """Load existing checkpoint records (if any) and initialize missing tasks."""
        resolved_path = Path(output_path or self.experiment.output_path)
        existing = load_checkpoint(resolved_path)
        records: dict[str, TaskRunRecord] = {}
        for task in tasks:
            if task.task_id in existing:
                records[task.task_id] = existing[task.task_id]
            else:
                records[task.task_id] = self._new_record(task)
        return records

    def _next_evidence_num(self, record: TaskRunRecord) -> int:
        if not record.evidence_registry:
            return 1
        nums = [int(ev.evidence_id[1:]) for ev in record.evidence_registry]
        return max(nums) + 1

    @staticmethod
    def _get_debate_snapshot(
        record: TaskRunRecord, round_idx: int
    ) -> DebateRoundSnapshot | None:
        for snap in record.debate_rounds:
            if snap.round_idx == round_idx:
                return snap
        return None

    def _get_or_create_debate_snapshot(
        self,
        record: TaskRunRecord,
        round_idx: int,
        active_evidence_ids_in: list[str],
    ) -> DebateRoundSnapshot:
        existing = self._get_debate_snapshot(record, round_idx)
        if existing is not None:
            return existing
        snap = DebateRoundSnapshot(
            round_idx=round_idx,
            active_evidence_ids_in=list(active_evidence_ids_in),
        )
        record.debate_rounds.append(snap)
        record.debate_rounds.sort(key=lambda s: s.round_idx)
        return snap

    def _validate_stage_and_model(self, stage: StageName, model_key: str) -> None:
        mode = self.experiment.run_mode

        if stage == StageName.STANDALONE_AUDITOR:
            if mode != RunMode.STANDALONE_AUDITOR:
                raise ValueError(
                    f"Stage '{stage.value}' requires run_mode='standalone_auditor', got '{mode.value}'."
                )
            if model_key != self.experiment.auditor_key:
                raise ValueError(
                    f"Stage '{stage.value}' requires auditor_key='{self.experiment.auditor_key}', got '{model_key}'."
                )
            return

        if mode == RunMode.STANDALONE_AUDITOR:
            raise ValueError(
                f"run_mode='standalone_auditor' only allows stage='standalone_auditor', got '{stage.value}'."
            )

        if stage == StageName.ROUND_0:
            if model_key not in self.experiment.judge_keys:
                raise ValueError(f"Model '{model_key}' is not in experiment.judge_keys.")
            return

        if stage in _ROUND_BY_DEBATE_STAGE:
            if mode != RunMode.EXTENDED_PIPELINE:
                raise ValueError(
                    f"Debate stage '{stage.value}' is not enabled in run_mode='{mode.value}'."
                )
            round_idx = _ROUND_BY_DEBATE_STAGE[stage]
            if round_idx > self.experiment.max_debate_rounds:
                raise ValueError(
                    f"Stage '{stage.value}' exceeds max_debate_rounds={self.experiment.max_debate_rounds}."
                )
            if model_key not in self.experiment.judge_keys:
                raise ValueError(f"Model '{model_key}' is not in experiment.judge_keys.")
            return

        if stage == StageName.CODE_AUDITOR:
            if model_key != self.experiment.auditor_key:
                raise ValueError(
                    f"Stage '{stage.value}' requires auditor_key='{self.experiment.auditor_key}', got '{model_key}'."
                )
            return

        raise ValueError(f"Stage '{stage.value}' is not directly executable via LLM calls.")

    def is_task_eligible(
        self,
        record: TaskRunRecord,
        stage: StageName,
        model_key: str,
    ) -> bool:
        """Determine whether a task needs an LLM call for (stage, model_key)."""
        if record.stop_reason != StopReason.IN_PROGRESS:
            return False

        if stage == StageName.STANDALONE_AUDITOR:
            return record.auditor_call is None

        if stage == StageName.ROUND_0:
            return (
                record.stage2_snapshot is None
                and model_key not in record.round0_calls
            )

        if stage in _ROUND_BY_DEBATE_STAGE:
            round_idx = _ROUND_BY_DEBATE_STAGE[stage]
            if record.stage2_snapshot is None or not record.stage2_snapshot.continued_to_debate:
                return False
            expected_prev = (
                StageName.STAGE_2
                if round_idx == 1
                else _DEBATE_STAGE_BY_ROUND[round_idx - 1]
            )
            if record.last_completed_stage != expected_prev:
                return False
            snap = self._get_debate_snapshot(record, round_idx)
            if snap is not None and model_key in snap.calls:
                return False
            return True

        if stage == StageName.CODE_AUDITOR:
            if record.auditor_call is not None:
                return False
            if self.experiment.run_mode == RunMode.NO_DEBATE_AUDITOR:
                return record.last_completed_stage == StageName.STAGE_2
            final_debate_stage = _DEBATE_STAGE_BY_ROUND[self.experiment.max_debate_rounds]
            return record.last_completed_stage == final_debate_stage

        return False

    # -----------------------------------------------------------------------
    # Deterministic State Transitions (Pure Python — Zero LLM Calls)
    # -----------------------------------------------------------------------

    def _finalize_round0_and_stage2(self, record: TaskRunRecord) -> None:
        """
        Execute Stage 2 once all 3 Round 0 judges have completed:
        1. Populate orchestrator-owned evidence_registry in canonical judge_keys order.
        2. Evaluate quorum (>= min_quorum) and unanimity.
        3. Record Stage2Snapshot (for offline reconstruction of configs 1-5) and decide next state.
        """
        if record.stage2_snapshot is not None:
            return

        valid_verdicts: dict[str, Verdict] = {}
        withdraw_judges: list[str] = []

        next_id = self._next_evidence_num(record)
        for jid in self.experiment.judge_keys:
            call = record.round0_calls[jid]
            if call.is_withdraw or call.verdict is None or call.parsed_payload is None:
                withdraw_judges.append(jid)
                continue

            valid_verdicts[jid] = call.verdict
            for ev in call.parsed_payload.get("evidences", []):
                ev_id = f"E{next_id}"
                next_id += 1
                record.evidence_registry.append(
                    EvidenceState(
                        evidence_id=ev_id,
                        category=ev["category"],
                        original_rationale=ev["rationale"],
                        suspicious_input=ev["suspicious_input"],
                        introduced_round=0,
                        source_judge_id=jid,
                        active=True,
                        argument_history=[
                            TurnArgument(
                                round_idx=0,
                                action="Proposal",
                                rationale=ev["rationale"],
                                source_judge_id=jid,
                            )
                        ],
                    )
                )

        has_quorum = len(valid_verdicts) >= self.experiment.min_quorum
        if not has_quorum:
            record.stage2_snapshot = Stage2Snapshot(
                valid_verdicts=valid_verdicts,
                withdraw_judges=withdraw_judges,
                has_quorum=False,
                is_unanimous=False,
                unanimous_verdict=None,
                early_termination_eligible=False,
                continued_to_debate=False,
            )
            record.final_verdict = None
            record.stop_reason = StopReason.NO_QUORUM
            record.last_completed_stage = StageName.STAGE_2
            return

        unique_verdicts = set(valid_verdicts.values())
        is_unanimous = len(unique_verdicts) == 1
        unanimous_verdict = next(iter(unique_verdicts)) if is_unanimous else None

        if self.experiment.run_mode == RunMode.NO_DEBATE_AUDITOR:
            record.stage2_snapshot = Stage2Snapshot(
                valid_verdicts=valid_verdicts,
                withdraw_judges=withdraw_judges,
                has_quorum=True,
                is_unanimous=is_unanimous,
                unanimous_verdict=unanimous_verdict,
                early_termination_eligible=is_unanimous,
                continued_to_debate=False,
            )
            if is_unanimous:
                record.final_verdict = unanimous_verdict
                record.stop_reason = StopReason.EARLY_TERMINATION
            else:
                record.stop_reason = StopReason.IN_PROGRESS
            record.last_completed_stage = StageName.STAGE_2
            return

        # EXTENDED_PIPELINE
        if not is_unanimous:
            continue_to_debate = True
        elif unanimous_verdict == Verdict.FAIL and self.experiment.continue_on_unanimous_fail:
            continue_to_debate = True
        elif unanimous_verdict == Verdict.PASS and self.experiment.continue_on_unanimous_pass:
            continue_to_debate = True
        else:
            continue_to_debate = False

        record.stage2_snapshot = Stage2Snapshot(
            valid_verdicts=valid_verdicts,
            withdraw_judges=withdraw_judges,
            has_quorum=True,
            is_unanimous=is_unanimous,
            unanimous_verdict=unanimous_verdict,
            early_termination_eligible=is_unanimous,
            continued_to_debate=continue_to_debate,
        )

        if not continue_to_debate:
            record.final_verdict = unanimous_verdict
            record.stop_reason = StopReason.EARLY_TERMINATION
        else:
            record.stop_reason = StopReason.IN_PROGRESS

        record.last_completed_stage = StageName.STAGE_2

    def _finalize_debate_round(self, record: TaskRunRecord, round_idx: int) -> None:
        """
        Execute Stage 3 round finalization once all 3 judges have completed round_idx:
        1. Check quorum (>= min_quorum).
        2. Update evidence_registry (append arguments, deactivate ONLY on unanimous Disagree
           among valid judges, add new_evidences in canonical judge_keys order).
        3. Check ONLY the 2 exit conditions (v2.1): unanimous convergence OR max_rounds (no stagnation).
        """
        stage = _DEBATE_STAGE_BY_ROUND[round_idx]
        snap = self._get_debate_snapshot(record, round_idx)
        assert snap is not None

        valid_calls: dict[str, ModelCallRecord] = {
            jid: snap.calls[jid]
            for jid in self.experiment.judge_keys
            if (
                not snap.calls[jid].is_withdraw
                and snap.calls[jid].verdict is not None
                and snap.calls[jid].parsed_payload is not None
            )
        }

        if len(valid_calls) < self.experiment.min_quorum:
            snap.has_quorum = False
            snap.converged = False
            snap.converged_verdict = None
            snap.active_evidence_ids_out = [e.evidence_id for e in record.evidence_registry if e.active]
            record.final_verdict = None
            record.stop_reason = StopReason.NO_QUORUM
            record.last_completed_stage = stage
            return

        # 1. Process assessments on currently active evidences (orchestrator owns active flag)
        valid_judge_ids = set(valid_calls.keys())
        active_by_id: dict[str, EvidenceState] = {
            ev.evidence_id: ev for ev in record.evidence_registry if ev.active
        }
        agree_judges: dict[str, set[str]] = {eid: set() for eid in active_by_id}
        disagree_judges: dict[str, set[str]] = {eid: set() for eid in active_by_id}

        for jid in self.experiment.judge_keys:
            if jid not in valid_calls:
                continue
            payload = valid_calls[jid].parsed_payload or {}
            for item in payload.get("evidence_assessments", []):
                eid = str(item.get("evidence_id", "")).strip()
                if eid not in active_by_id:
                    continue
                action = item["action"]
                active_by_id[eid].argument_history.append(
                    TurnArgument(
                        round_idx=round_idx,
                        action=action,
                        rationale=item["rationale"],
                        source_judge_id=jid,
                    )
                )
                if action == "Agree":
                    agree_judges[eid].add(jid)
                elif action == "Disagree":
                    disagree_judges[eid].add(jid)

        for eid, ev in active_by_id.items():
            # Deactivate ONLY if zero valid judges agreed AND every valid judge explicitly disagreed
            if not agree_judges[eid] and valid_judge_ids.issubset(disagree_judges[eid]):
                ev.active = False
                ev.deactivated_round = round_idx

        # 2. Register new evidences introduced in this round (always active for next round/auditor)
        next_id = self._next_evidence_num(record)
        for jid in self.experiment.judge_keys:
            if jid not in valid_calls:
                continue
            payload = valid_calls[jid].parsed_payload or {}
            for ne in payload.get("new_evidences", []):
                ev_id = f"E{next_id}"
                next_id += 1
                record.evidence_registry.append(
                    EvidenceState(
                        evidence_id=ev_id,
                        category=ne["category"],
                        original_rationale=ne["rationale"],
                        suspicious_input=ne["suspicious_input"],
                        introduced_round=round_idx,
                        source_judge_id=jid,
                        active=True,
                        argument_history=[
                            TurnArgument(
                                round_idx=round_idx,
                                action="Proposal",
                                rationale=ne["rationale"],
                                source_judge_id=jid,
                            )
                        ],
                    )
                )

        snap.has_quorum = True
        snap.active_evidence_ids_out = [e.evidence_id for e in record.evidence_registry if e.active]

        unique_verdicts = {c.verdict for c in valid_calls.values() if c.verdict is not None}
        converged = len(unique_verdicts) == 1
        converged_verdict = next(iter(unique_verdicts)) if converged else None

        snap.converged = converged
        snap.converged_verdict = converged_verdict
        record.last_completed_stage = stage

        if converged:
            record.final_verdict = converged_verdict
            record.stop_reason = StopReason.DEBATE_CONVERGENCE
        else:
            # No stagnation exit: continue to next debate round or proceed to Stage 4 after round 3
            record.stop_reason = StopReason.IN_PROGRESS

    @staticmethod
    def _finalize_auditor_call(
        record: TaskRunRecord,
        call: ModelCallRecord,
        stage: StageName,
    ) -> None:
        record.auditor_call = call
        record.last_completed_stage = stage
        if call.is_withdraw or call.verdict is None:
            record.final_verdict = None
            record.stop_reason = StopReason.AUDITOR_FAILED
        else:
            record.final_verdict = call.verdict
            record.stop_reason = (
                StopReason.STANDALONE_DONE
                if stage == StageName.STANDALONE_AUDITOR
                else StopReason.AUDITOR_RESOLVED
            )

    # -----------------------------------------------------------------------
    # Async Batch Execution (1 Model in VRAM at a Time) & Full Pipeline Runner
    # -----------------------------------------------------------------------

    def _build_prompt_for_stage(
        self,
        task: ManifestTask,
        record: TaskRunRecord,
        stage: StageName,
        model_key: str,
    ) -> tuple[BuiltPrompt, int]:
        model_cfg = self.bundle.get_model(model_key)

        if stage in (StageName.ROUND_0, StageName.STANDALONE_AUDITOR):
            return self.prompt_builder.build_round0(task, model_cfg), 0

        if stage in _ROUND_BY_DEBATE_STAGE:
            round_idx = _ROUND_BY_DEBATE_STAGE[stage]
            built = self.prompt_builder.build_debate(
                task=task,
                model_cfg=model_cfg,
                evidences=record.evidence_registry,
                round_idx=round_idx,
                permutation_seed=self.experiment.permutation_seed,
            )
            return built, round_idx

        if stage == StageName.CODE_AUDITOR:
            built = self.prompt_builder.build_auditor(
                task=task,
                model_cfg=model_cfg,
                evidences=record.evidence_registry,
                source_round_idx=None,
                permutation_seed=self.experiment.permutation_seed,
            )
            auditor_round_idx = len(record.debate_rounds) + 1
            return built, auditor_round_idx

        raise ValueError(f"Unsupported stage for prompt building: {stage.value}")

    async def run_stage_for_model(
        self,
        tasks: list[ManifestTask],
        stage: StageName,
        model_key: str,
        output_path: str | Path | None = None,
        records: dict[str, TaskRunRecord] | None = None,
    ) -> tuple[dict[str, TaskRunRecord], StageExecutionSummary]:
        """
        Execute a single (stage, model_key) batch across all eligible tasks concurrently
        (continuous batching bounded by VLLMClient semaphore), persisting every task update
        to JSONL immediately with flush(). Safe to re-run for resume.
        """
        self._validate_stage_and_model(stage, model_key)
        resolved_out = Path(output_path or self.experiment.output_path)

        if records is None:
            records = self.load_or_init_records(tasks, output_path=resolved_out)

        model_cfg = self.bundle.get_model(model_key)
        force_free = model_key in self.force_free_generation_models
        eligible_tasks = [
            t for t in tasks if self.is_task_eligible(records[t.task_id], stage, model_key)
        ]

        summary = StageExecutionSummary(
            stage=stage,
            model_key=model_key,
            total_tasks=len(tasks),
            eligible_tasks=len(eligible_tasks),
            skipped_tasks=len(tasks) - len(eligible_tasks),
        )

        if not eligible_tasks:
            return records, summary

        async def _run_one(
            task: ManifestTask,
        ) -> tuple[str, BuiltPrompt, ModelCallRecord]:
            rec = records[task.task_id]
            built_prompt, round_idx = self._build_prompt_for_stage(task, rec, stage, model_key)
            call_rec = await call_and_validate(
                client=self.client,
                model_cfg=model_cfg,
                judge_id=model_key,
                built_prompt=built_prompt,
                stage=stage,
                round_idx=round_idx,
                force_free_generation=force_free,
                retry_seed_step=self.retry_seed_step,
            )
            return task.task_id, built_prompt, call_rec

        coros = [_run_one(t) for t in eligible_tasks]

        for fut in asyncio.as_completed(coros):
            task_id, built_prompt, call_rec = await fut
            rec = records[task_id]
            summary.processed_tasks += 1
            if call_rec.is_withdraw:
                summary.withdraw_count += 1

            was_in_progress = rec.stop_reason == StopReason.IN_PROGRESS

            if stage == StageName.ROUND_0:
                rec.round0_calls[model_key] = call_rec
                if all(jk in rec.round0_calls for jk in self.experiment.judge_keys):
                    self._finalize_round0_and_stage2(rec)

            elif stage in _ROUND_BY_DEBATE_STAGE:
                round_idx = _ROUND_BY_DEBATE_STAGE[stage]
                snap = self._get_or_create_debate_snapshot(
                    rec, round_idx, built_prompt.ordered_evidence_ids
                )
                snap.calls[model_key] = call_rec
                if all(jk in snap.calls for jk in self.experiment.judge_keys):
                    self._finalize_debate_round(rec, round_idx)

            elif stage in (StageName.CODE_AUDITOR, StageName.STANDALONE_AUDITOR):
                self._finalize_auditor_call(rec, call_rec, stage)

            if was_in_progress and rec.stop_reason != StopReason.IN_PROGRESS:
                summary.finalized_tasks += 1

            append_checkpoint_record(resolved_out, rec)

        return records, summary

    async def run_all(
        self,
        tasks: list[ManifestTask],
        output_path: str | Path | None = None,
    ) -> dict[str, TaskRunRecord]:
        """
        Run the entire configured pipeline end-to-end in batch-per-model order.
        Supports automatic resume from output_path.
        """
        resolved_out = Path(output_path or self.experiment.output_path)
        records = self.load_or_init_records(tasks, output_path=resolved_out)
        mode = self.experiment.run_mode

        if mode == RunMode.STANDALONE_AUDITOR:
            records, _ = await self.run_stage_for_model(
                tasks=tasks,
                stage=StageName.STANDALONE_AUDITOR,
                model_key=self.experiment.auditor_key,
                output_path=resolved_out,
                records=records,
            )
            return records

        # Stage 1 (Round 0) -> auto-transitions to Stage 2 once all 3 judges finish
        for jk in self.experiment.judge_keys:
            records, _ = await self.run_stage_for_model(
                tasks=tasks,
                stage=StageName.ROUND_0,
                model_key=jk,
                output_path=resolved_out,
                records=records,
            )

        # Stage 3 (Debate Rounds 1..max_debate_rounds, EXTENDED_PIPELINE only)
        if mode == RunMode.EXTENDED_PIPELINE:
            for round_idx in range(1, self.experiment.max_debate_rounds + 1):
                stage = _DEBATE_STAGE_BY_ROUND[round_idx]
                for jk in self.experiment.judge_keys:
                    records, _ = await self.run_stage_for_model(
                        tasks=tasks,
                        stage=stage,
                        model_key=jk,
                        output_path=resolved_out,
                        records=records,
                    )

        # Stage 4 (Code Auditor on remaining post-round-3 deadlocks or no-debate disagreements)
        records, _ = await self.run_stage_for_model(
            tasks=tasks,
            stage=StageName.CODE_AUDITOR,
            model_key=self.experiment.auditor_key,
            output_path=resolved_out,
            records=records,
        )
        return records