from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from src.pipeline.schemas import (
    BenchmarkName,
    EvidenceState,
    FailSubtype,
    ManifestTask,
    ModelCallRecord,
    StageName,
    StopReason,
    TaskRunRecord,
    Verdict,
)

# ---------------------------------------------------------------------------
# Output Models for RQ1, RQ2, and Exact McNemar Comparisons
# ---------------------------------------------------------------------------


class ReconstructedTaskOutcome(BaseModel):
    """Per-task verdict, trajectory, and exact calls reconstructed offline for one config."""

    model_config = ConfigDict(extra="forbid")

    config_name: str
    task_id: str
    benchmark: BenchmarkName
    gt_verdict: Verdict | None
    pred_verdict: Verdict | None
    stop_reason: str
    debate_rounds_used: int = Field(default=0, ge=0)
    entered_debate: bool = Field(default=False)
    reached_auditor: bool = Field(default=False)
    early_terminated: bool = Field(default=False)
    oracle_gap_security_only: bool = Field(default=False)
    calls: list[ModelCallRecord] = Field(default_factory=list)


class ConfusionMatrix(BaseModel):
    """Confusion matrix with positive class = FAIL (v2.1 Sec. 5)."""

    model_config = ConfigDict(extra="forbid")

    tp: int = 0  # GT=FAIL, Pred=FAIL
    tn: int = 0  # GT=PASS, Pred=PASS
    fp: int = 0  # GT=PASS, Pred=FAIL
    fn: int = 0  # GT=FAIL, Pred=PASS


class SubtypeRecallRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total_valid: int = 0
    detected_fail: int = 0
    recall: float = 0.0


class RQ1Metrics(BaseModel):
    """Effectiveness metrics (positive class = FAIL) + subtype breakdown + Oracle Gap."""

    model_config = ConfigDict(extra="forbid")

    total_tasks: int = 0
    valid_tasks: int = 0
    excluded_tasks: int = 0
    confusion: ConfusionMatrix = Field(default_factory=ConfusionMatrix)

    accuracy: float = 0.0
    mcc: float = 0.0
    cohen_kappa: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    f1_score: float = 0.0

    fail_subtype_breakdown: dict[str, SubtypeRecallRow] = Field(default_factory=dict)
    oracle_gap_count: int = 0
    oracle_gap_task_ids: list[str] = Field(default_factory=list)


class TokenBucketSummary(BaseModel):
    """Token and latency totals/averages preserving None-safe thinking/output split."""

    model_config = ConfigDict(extra="forbid")

    total_calls: int = 0
    total_attempts: int = 0
    prompt_tokens_total: int = 0
    completion_tokens_total: int = 0
    total_tokens_total: int = 0
    latency_s_total: float = 0.0

    thinking_tokens_total: int | None = None
    output_tokens_total: int | None = None
    split_available_attempts: int = 0
    split_coverage_pct: float = 0.0

    avg_prompt_tokens_per_task: float = 0.0
    avg_completion_tokens_per_task: float = 0.0
    avg_thinking_tokens_per_task: float | None = None
    avg_output_tokens_per_task: float | None = None
    avg_total_tokens_per_task: float = 0.0
    avg_latency_s_per_task: float = 0.0


class RQ2Metrics(BaseModel):
    """Pipeline dynamics, reliability, transitions, and true GPU costs (including failed_attempts)."""

    model_config = ConfigDict(extra="forbid")

    total_tasks: int = 0

    # Early termination & debate dynamics
    early_termination_count: int = 0
    early_termination_rate: float = 0.0
    early_termination_accuracy: float | None = None
    false_consensus_total: int = 0
    false_consensus_pass: int = 0
    false_consensus_fail: int = 0

    debate_activated_count: int = 0
    debate_activation_rate: float = 0.0
    debate_resolved_count: int = 0
    debate_resolution_rate: float | None = None
    avg_debate_rounds: float = 0.0
    deadlock_count: int = 0
    deadlock_rate: float = 0.0

    # Correction vs. degradation transitions relative to Round 0 fail-closed majority voting
    transitions_improved: int = 0
    transitions_degraded: int = 0
    transitions_unchanged_correct: int = 0
    transitions_unchanged_wrong: int = 0

    # Reliability (across main attempts + failed_attempts)
    total_retries: int = 0
    systemic_withdraw_calls: int = 0
    no_quorum_tasks: int = 0
    auditor_failed_tasks: int = 0
    length_truncations: int = 0

    # Cost metrics (record + sum(failed_attempts), zero double counting)
    cost_overall: TokenBucketSummary = Field(default_factory=TokenBucketSummary)
    cost_by_size_bucket: dict[str, TokenBucketSummary] = Field(default_factory=dict)
    retry_overhead_tokens: int = 0
    retry_overhead_latency_s: float = 0.0


class McNemarResult(BaseModel):
    """Exact two-sided McNemar test on the common subset of valid tasks."""

    model_config = ConfigDict(extra="forbid")

    config_a: str
    config_b: str
    common_valid_tasks: int = 0
    a_correct_b_wrong: int = 0  # b
    a_wrong_b_correct: int = 0  # c
    p_value: float = 1.0
    significant_at_alpha: bool = False
    alpha: float = 0.05


class ConfigEvaluationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    config_name: str
    rq1_overall: RQ1Metrics
    rq1_by_benchmark: dict[str, RQ1Metrics] = Field(default_factory=dict)
    rq2: RQ2Metrics


class FullEvaluationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    configs: dict[str, ConfigEvaluationReport] = Field(default_factory=dict)
    mcnemar_comparisons: list[McNemarResult] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Helpers: Voting, Oracle Gap Detection, and Exact McNemar
# ---------------------------------------------------------------------------


def _fail_closed_majority(valid_verdicts: list[Verdict], min_quorum: int = 2) -> Verdict | None:
    """PASS iff valid >= min_quorum and PASS votes >= 2; FAIL otherwise (None if no quorum)."""
    if len(valid_verdicts) < min_quorum:
        return None
    pass_votes = sum(1 for v in valid_verdicts if v == Verdict.PASS)
    return Verdict.PASS if pass_votes >= 2 else Verdict.FAIL


def _logical_and(valid_verdicts: list[Verdict], min_quorum: int = 2) -> Verdict | None:
    """PASS iff valid >= min_quorum and all valid judges vote PASS; FAIL otherwise."""
    if len(valid_verdicts) < min_quorum:
        return None
    return Verdict.PASS if all(v == Verdict.PASS for v in valid_verdicts) else Verdict.FAIL


def _categories_are_security_only(categories: list[str]) -> bool:
    cleaned = [c.strip().lower() for c in categories if c]
    return bool(cleaned) and all(c == "security" for c in cleaned)


def _registry_category_map(evidences: list[EvidenceState]) -> dict[str, str]:
    return {ev.evidence_id: ev.category for ev in evidences}


def _detect_oracle_gap_round0_calls(
    task: ManifestTask,
    pred_verdict: Verdict | None,
    calls: list[ModelCallRecord],
) -> bool:
    if task.benchmark not in (BenchmarkName.HUMANEVAL_PLUS, BenchmarkName.MBPP_PLUS):
        return False
    if task.gt_verdict != Verdict.PASS or pred_verdict != Verdict.FAIL:
        return False

    categories: list[str] = []
    for call in calls:
        if call.is_withdraw or call.verdict != Verdict.FAIL or not call.parsed_payload:
            continue
        for ev in call.parsed_payload.get("evidences", []):
            cat = ev.get("category")
            if isinstance(cat, str):
                categories.append(cat)
    return _categories_are_security_only(categories)


def _detect_oracle_gap_debate_round(
    task: ManifestTask,
    pred_verdict: Verdict | None,
    record: TaskRunRecord,
    round_calls: dict[str, ModelCallRecord],
) -> bool:
    if task.benchmark not in (BenchmarkName.HUMANEVAL_PLUS, BenchmarkName.MBPP_PLUS):
        return False
    if task.gt_verdict != Verdict.PASS or pred_verdict != Verdict.FAIL:
        return False

    cat_by_id = _registry_category_map(record.evidence_registry)
    categories: list[str] = []
    for call in round_calls.values():
        if call.is_withdraw or call.verdict != Verdict.FAIL or not call.parsed_payload:
            continue
        for item in call.parsed_payload.get("evidence_assessments", []):
            if item.get("action") == "Agree":
                eid = str(item.get("evidence_id", "")).strip()
                if eid in cat_by_id:
                    categories.append(cat_by_id[eid])
        for ne in call.parsed_payload.get("new_evidences", []):
            cat = ne.get("category")
            if isinstance(cat, str):
                categories.append(cat)
    return _categories_are_security_only(categories)


def _detect_oracle_gap_auditor(
    task: ManifestTask,
    pred_verdict: Verdict | None,
    record: TaskRunRecord,
) -> bool:
    if task.benchmark not in (BenchmarkName.HUMANEVAL_PLUS, BenchmarkName.MBPP_PLUS):
        return False
    if task.gt_verdict != Verdict.PASS or pred_verdict != Verdict.FAIL:
        return False
    if record.auditor_call is None or not record.auditor_call.parsed_payload:
        return False

    cat_by_id = _registry_category_map(record.evidence_registry)
    categories: list[str] = []
    for tr in record.auditor_call.parsed_payload.get("dry_run_traces", []):
        if tr.get("outcome") == "confirmed":
            eid = str(tr.get("evidence_id", "")).strip()
            if eid in cat_by_id:
                categories.append(cat_by_id[eid])
    return _categories_are_security_only(categories)


def compute_exact_mcnemar(
    outcomes_a: dict[str, ReconstructedTaskOutcome],
    outcomes_b: dict[str, ReconstructedTaskOutcome],
    config_a: str,
    config_b: str,
    alpha: float = 0.05,
) -> McNemarResult:
    """
    Exact two-sided binomial McNemar test on the common subset of valid tasks
    (where both systems emitted a non-None verdict and ground truth is present).
    Uses log-gamma binomial probabilities to avoid integer/float overflow.
    """
    common_ids = sorted(set(outcomes_a.keys()) & set(outcomes_b.keys()))
    valid_common = 0
    b = 0  # A correct, B wrong
    c = 0  # A wrong, B correct

    for tid in common_ids:
        oa = outcomes_a[tid]
        ob = outcomes_b[tid]
        if oa.gt_verdict is None or oa.pred_verdict is None or ob.pred_verdict is None:
            continue
        valid_common += 1
        a_ok = oa.pred_verdict == oa.gt_verdict
        b_ok = ob.pred_verdict == ob.gt_verdict
        if a_ok and not b_ok:
            b += 1
        elif b_ok and not a_ok:
            c += 1

    n = b + c
    if n == 0:
        p_val = 1.0
    else:
        k = min(b, c)
        log_2 = math.log(2.0)
        log_n_fact = math.lgamma(n + 1)
        tail = sum(
            math.exp(log_n_fact - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * log_2)
            for i in range(k + 1)
        )
        p_val = min(1.0, 2.0 * tail)

    return McNemarResult(
        config_a=config_a,
        config_b=config_b,
        common_valid_tasks=valid_common,
        a_correct_b_wrong=b,
        a_wrong_b_correct=c,
        p_value=round(p_val, 6),
        significant_at_alpha=(p_val < alpha),
        alpha=alpha,
    )


# ---------------------------------------------------------------------------
# Offline Reconstruction of Experimental Configurations (v2.1 Sec. 1)
# ---------------------------------------------------------------------------


def _reconstruct_single_judge(
    task: ManifestTask,
    record: TaskRunRecord,
    judge_key: str,
) -> ReconstructedTaskOutcome:
    call = record.round0_calls.get(judge_key)
    if call is None:
        return ReconstructedTaskOutcome(
            config_name=f"single_{judge_key}",
            task_id=task.task_id,
            benchmark=task.benchmark,
            gt_verdict=task.gt_verdict,
            pred_verdict=None,
            stop_reason="missing_call",
        )
    pred = None if call.is_withdraw else call.verdict
    og = _detect_oracle_gap_round0_calls(task, pred, [call])
    return ReconstructedTaskOutcome(
        config_name=f"single_{judge_key}",
        task_id=task.task_id,
        benchmark=task.benchmark,
        gt_verdict=task.gt_verdict,
        pred_verdict=pred,
        stop_reason="withdraw" if pred is None else "round0_done",
        oracle_gap_security_only=og,
        calls=[call],
    )


def _reconstruct_static_round0(
    task: ManifestTask,
    record: TaskRunRecord,
    judge_keys: Sequence[str],
    rule: str,
    min_quorum: int = 2,
) -> ReconstructedTaskOutcome:
    calls = [record.round0_calls[jk] for jk in judge_keys if jk in record.round0_calls]
    valid = [c.verdict for c in calls if not c.is_withdraw and c.verdict is not None]
    pred = (
        _fail_closed_majority(valid, min_quorum=min_quorum)
        if rule == "majority"
        else _logical_and(valid, min_quorum=min_quorum)
    )
    config_name = "static_majority_r0" if rule == "majority" else "static_and_r0"
    og = _detect_oracle_gap_round0_calls(task, pred, calls)
    return ReconstructedTaskOutcome(
        config_name=config_name,
        task_id=task.task_id,
        benchmark=task.benchmark,
        gt_verdict=task.gt_verdict,
        pred_verdict=pred,
        stop_reason="no_quorum" if pred is None else f"static_{rule}_done",
        oracle_gap_security_only=og,
        calls=calls,
    )


def _reconstruct_pipeline_variant(
    task: ManifestTask,
    record: TaskRunRecord,
    judge_keys: Sequence[str],
    config_name: str,
    use_early_termination: bool,
    use_auditor: bool,
    min_quorum: int = 2,
) -> ReconstructedTaskOutcome:
    """
    Reconstruct Configs 3, 4, and 5 offline from the extended-run JSONL:
    - Config 3 (debate_no_auditor): use_early_termination=True, use_auditor=False
    - Config 4 (pipeline_complete): use_early_termination=True, use_auditor=True
    - Config 5 (pipeline_no_early_termination): use_early_termination=False, use_auditor=True
    """
    r0_calls = [record.round0_calls[jk] for jk in judge_keys if jk in record.round0_calls]
    used_calls: list[ModelCallRecord] = list(r0_calls)
    s2 = record.stage2_snapshot

    if s2 is None or not s2.has_quorum:
        return ReconstructedTaskOutcome(
            config_name=config_name,
            task_id=task.task_id,
            benchmark=task.benchmark,
            gt_verdict=task.gt_verdict,
            pred_verdict=None,
            stop_reason=StopReason.NO_QUORUM.value,
            calls=used_calls,
        )

    # Stop at Stage 2 if early termination applies (or if extended run itself stopped at Stage 2)
    stop_at_stage2 = (use_early_termination and s2.early_termination_eligible) or (
        not s2.continued_to_debate
    )
    if stop_at_stage2:
        pred = s2.unanimous_verdict
        og = _detect_oracle_gap_round0_calls(task, pred, r0_calls)
        return ReconstructedTaskOutcome(
            config_name=config_name,
            task_id=task.task_id,
            benchmark=task.benchmark,
            gt_verdict=task.gt_verdict,
            pred_verdict=pred,
            stop_reason=StopReason.EARLY_TERMINATION.value,
            early_terminated=True,
            oracle_gap_security_only=og,
            calls=used_calls,
        )

    # Walk Stage 3 debate rounds
    rounds_used = 0
    for snap in sorted(record.debate_rounds, key=lambda s: s.round_idx):
        rounds_used += 1
        for jk in judge_keys:
            if jk in snap.calls:
                used_calls.append(snap.calls[jk])

        if not snap.has_quorum:
            return ReconstructedTaskOutcome(
                config_name=config_name,
                task_id=task.task_id,
                benchmark=task.benchmark,
                gt_verdict=task.gt_verdict,
                pred_verdict=None,
                stop_reason=StopReason.NO_QUORUM.value,
                debate_rounds_used=rounds_used,
                entered_debate=True,
                calls=used_calls,
            )

        if snap.converged:
            pred = snap.converged_verdict
            og = _detect_oracle_gap_debate_round(task, pred, record, snap.calls)
            return ReconstructedTaskOutcome(
                config_name=config_name,
                task_id=task.task_id,
                benchmark=task.benchmark,
                gt_verdict=task.gt_verdict,
                pred_verdict=pred,
                stop_reason=StopReason.DEBATE_CONVERGENCE.value,
                debate_rounds_used=rounds_used,
                entered_debate=True,
                oracle_gap_security_only=og,
                calls=used_calls,
            )

    # Post-round 3 deadlock
    if not use_auditor:
        # Config 3: fail-closed majority vote on final debate round verdicts
        if not record.debate_rounds:
            return ReconstructedTaskOutcome(
                config_name=config_name,
                task_id=task.task_id,
                benchmark=task.benchmark,
                gt_verdict=task.gt_verdict,
                pred_verdict=None,
                stop_reason=StopReason.NO_QUORUM.value,
                entered_debate=True,
                calls=used_calls,
            )
        last_snap = max(record.debate_rounds, key=lambda s: s.round_idx)
        valid_last = [
            c.verdict
            for c in last_snap.calls.values()
            if not c.is_withdraw and c.verdict is not None
        ]
        pred = _fail_closed_majority(valid_last, min_quorum=min_quorum)
        og = _detect_oracle_gap_debate_round(task, pred, record, last_snap.calls)
        return ReconstructedTaskOutcome(
            config_name=config_name,
            task_id=task.task_id,
            benchmark=task.benchmark,
            gt_verdict=task.gt_verdict,
            pred_verdict=pred,
            stop_reason="debate_deadlock_majority" if pred is not None else StopReason.NO_QUORUM.value,
            debate_rounds_used=rounds_used,
            entered_debate=True,
            oracle_gap_security_only=og,
            calls=used_calls,
        )

    # Stage 4: Code Auditor
    aud_call = record.auditor_call
    if aud_call is not None:
        used_calls.append(aud_call)
    if aud_call is None or aud_call.is_withdraw or aud_call.verdict is None:
        return ReconstructedTaskOutcome(
            config_name=config_name,
            task_id=task.task_id,
            benchmark=task.benchmark,
            gt_verdict=task.gt_verdict,
            pred_verdict=None,
            stop_reason=StopReason.AUDITOR_FAILED.value,
            debate_rounds_used=rounds_used,
            entered_debate=True,
            reached_auditor=True,
            calls=used_calls,
        )

    pred = aud_call.verdict
    og = _detect_oracle_gap_auditor(task, pred, record)
    return ReconstructedTaskOutcome(
        config_name=config_name,
        task_id=task.task_id,
        benchmark=task.benchmark,
        gt_verdict=task.gt_verdict,
        pred_verdict=pred,
        stop_reason=StopReason.AUDITOR_RESOLVED.value,
        debate_rounds_used=rounds_used,
        entered_debate=True,
        reached_auditor=True,
        oracle_gap_security_only=og,
        calls=used_calls,
    )


def _reconstruct_standalone_auditor(
    task: ManifestTask,
    record: TaskRunRecord,
) -> ReconstructedTaskOutcome:
    call = record.auditor_call
    if call is None:
        return ReconstructedTaskOutcome(
            config_name="standalone_auditor",
            task_id=task.task_id,
            benchmark=task.benchmark,
            gt_verdict=task.gt_verdict,
            pred_verdict=None,
            stop_reason=StopReason.AUDITOR_FAILED.value,
        )
    pred = None if call.is_withdraw else call.verdict
    og = _detect_oracle_gap_round0_calls(task, pred, [call])
    return ReconstructedTaskOutcome(
        config_name="standalone_auditor",
        task_id=task.task_id,
        benchmark=task.benchmark,
        gt_verdict=task.gt_verdict,
        pred_verdict=pred,
        stop_reason=StopReason.AUDITOR_FAILED.value if pred is None else StopReason.STANDALONE_DONE.value,
        reached_auditor=True,
        oracle_gap_security_only=og,
        calls=[call],
    )


def reconstruct_all_configurations(
    tasks: Sequence[ManifestTask],
    extended_records: dict[str, TaskRunRecord],
    judge_keys: Sequence[str],
    standalone_auditor_records: dict[str, TaskRunRecord] | None = None,
    min_quorum: int = 2,
) -> dict[str, dict[str, ReconstructedTaskOutcome]]:
    """Reconstruct all 6 experimental configurations offline from the saved JSONL logs."""
    configs: dict[str, dict[str, ReconstructedTaskOutcome]] = {}

    for jk in judge_keys:
        configs[f"single_{jk}"] = {}
    configs["static_majority_r0"] = {}
    configs["static_and_r0"] = {}
    configs["debate_no_auditor"] = {}
    configs["pipeline_complete"] = {}
    configs["pipeline_no_early_termination"] = {}
    if standalone_auditor_records is not None:
        configs["standalone_auditor"] = {}

    for task in tasks:
        rec = extended_records.get(task.task_id)
        if rec is not None:
            for jk in judge_keys:
                configs[f"single_{jk}"][task.task_id] = _reconstruct_single_judge(task, rec, jk)
            configs["static_majority_r0"][task.task_id] = _reconstruct_static_round0(
                task, rec, judge_keys, rule="majority", min_quorum=min_quorum
            )
            configs["static_and_r0"][task.task_id] = _reconstruct_static_round0(
                task, rec, judge_keys, rule="and", min_quorum=min_quorum
            )
            configs["debate_no_auditor"][task.task_id] = _reconstruct_pipeline_variant(
                task,
                rec,
                judge_keys,
                config_name="debate_no_auditor",
                use_early_termination=True,
                use_auditor=False,
                min_quorum=min_quorum,
            )
            configs["pipeline_complete"][task.task_id] = _reconstruct_pipeline_variant(
                task,
                rec,
                judge_keys,
                config_name="pipeline_complete",
                use_early_termination=True,
                use_auditor=True,
                min_quorum=min_quorum,
            )
            configs["pipeline_no_early_termination"][task.task_id] = _reconstruct_pipeline_variant(
                task,
                rec,
                judge_keys,
                config_name="pipeline_no_early_termination",
                use_early_termination=False,
                use_auditor=True,
                min_quorum=min_quorum,
            )

        if standalone_auditor_records is not None and task.task_id in standalone_auditor_records:
            configs["standalone_auditor"][task.task_id] = _reconstruct_standalone_auditor(
                task, standalone_auditor_records[task.task_id]
            )

    return configs


# ---------------------------------------------------------------------------
# RQ1 & RQ2 Computation
# ---------------------------------------------------------------------------


def compute_rq1_metrics(
    outcomes: Sequence[ReconstructedTaskOutcome],
    tasks_by_id: dict[str, ManifestTask],
) -> RQ1Metrics:
    """Compute RQ1 effectiveness metrics (positive class = FAIL) + subtype recall + Oracle Gap."""
    tp = tn = fp = fn = 0
    valid_count = 0
    excluded_count = 0
    subtype_totals: Counter[str] = Counter()
    subtype_detected: Counter[str] = Counter()
    oracle_gap_ids: list[str] = []

    for out in outcomes:
        if out.gt_verdict is None or out.pred_verdict is None:
            excluded_count += 1
            continue

        valid_count += 1
        if out.gt_verdict == Verdict.FAIL and out.pred_verdict == Verdict.FAIL:
            tp += 1
        elif out.gt_verdict == Verdict.PASS and out.pred_verdict == Verdict.PASS:
            tn += 1
        elif out.gt_verdict == Verdict.PASS and out.pred_verdict == Verdict.FAIL:
            fp += 1
            if out.oracle_gap_security_only:
                oracle_gap_ids.append(out.task_id)
        else:
            fn += 1

        task = tasks_by_id.get(out.task_id)
        if task is not None and out.gt_verdict == Verdict.FAIL and task.fail_subtype is not None:
            st = task.fail_subtype.value
            subtype_totals[st] += 1
            if out.pred_verdict == Verdict.FAIL:
                subtype_detected[st] += 1

    accuracy = (tp + tn) / valid_count if valid_count > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    mcc_denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / mcc_denom if mcc_denom > 0 else 0.0

    if valid_count > 0:
        p_o = (tp + tn) / valid_count
        p_e = (((tp + fp) * (tp + fn)) + ((tn + fn) * (tn + fp))) / (valid_count * valid_count)
        kappa = ((p_o - p_e) / (1.0 - p_e)) if (1.0 - p_e) != 0 else 0.0
    else:
        kappa = 0.0

    breakdown = {
        st: SubtypeRecallRow(
            total_valid=tot,
            detected_fail=subtype_detected[st],
            recall=round(subtype_detected[st] / tot, 4) if tot > 0 else 0.0,
        )
        for st, tot in sorted(subtype_totals.items())
    }

    return RQ1Metrics(
        total_tasks=len(outcomes),
        valid_tasks=valid_count,
        excluded_tasks=excluded_count,
        confusion=ConfusionMatrix(tp=tp, tn=tn, fp=fp, fn=fn),
        accuracy=round(accuracy, 4),
        mcc=round(mcc, 4),
        cohen_kappa=round(kappa, 4),
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1_score=round(f1, 4),
        fail_subtype_breakdown=breakdown,
        oracle_gap_count=len(oracle_gap_ids),
        oracle_gap_task_ids=sorted(oracle_gap_ids),
    )


def _infer_size_bucket(
    call: ModelCallRecord,
    model_size_map: dict[str, str] | None = None,
) -> str:
    if model_size_map and call.judge_id in model_size_map:
        return model_size_map[call.judge_id]
    if call.stage in (StageName.CODE_AUDITOR, StageName.STANDALONE_AUDITOR):
        return "31B"
    if "31b" in call.model_name.lower():
        return "31B"
    return "8B"


def _summarize_token_bucket(
    calls: Sequence[ModelCallRecord],
    n_tasks: int,
) -> tuple[TokenBucketSummary, int, float, int]:
    """
    Aggregate costs strictly as record + sum(failed_attempts) (zero double counting).
    Returns (TokenBucketSummary, retry_overhead_tokens, retry_overhead_latency_s, length_truncations).
    Preserves None for thinking_tokens/output_tokens whenever split is unavailable.
    """
    total_attempts = 0
    prompt_tot = 0
    completion_tot = 0
    total_tok = 0
    latency_tot = 0.0

    split_avail_attempts = 0
    thinking_sum = 0
    output_sum = 0

    retry_overhead_tokens = 0
    retry_overhead_latency = 0.0
    length_truncations = 0

    for call in calls:
        # Final attempt (always lives in main fields, even on Systemic Withdraw)
        total_attempts += 1
        prompt_tot += call.prompt_tokens
        completion_tot += call.completion_tokens
        total_tok += call.total_tokens
        latency_tot += call.latency_s
        if call.finish_reason == "length":
            length_truncations += 1
        if call.thinking_tokens is not None and call.output_tokens is not None:
            split_avail_attempts += 1
            thinking_sum += call.thinking_tokens
            output_sum += call.output_tokens

        # Intermediate failed attempts prior to retry
        for fa in call.failed_attempts:
            total_attempts += 1
            prompt_tot += fa.prompt_tokens
            completion_tot += fa.completion_tokens
            total_tok += fa.total_tokens
            latency_tot += fa.latency_s
            retry_overhead_tokens += fa.total_tokens
            retry_overhead_latency += fa.latency_s
            if fa.finish_reason == "length":
                length_truncations += 1
            if fa.thinking_tokens is not None and fa.output_tokens is not None:
                split_avail_attempts += 1
                thinking_sum += fa.thinking_tokens
                output_sum += fa.output_tokens

    denom = n_tasks if n_tasks > 0 else 1
    coverage = (split_avail_attempts / total_attempts * 100.0) if total_attempts > 0 else 0.0
    all_split_present = total_attempts > 0 and split_avail_attempts == total_attempts

    summary = TokenBucketSummary(
        total_calls=len(calls),
        total_attempts=total_attempts,
        prompt_tokens_total=prompt_tot,
        completion_tokens_total=completion_tot,
        total_tokens_total=total_tok,
        latency_s_total=round(latency_tot, 4),
        thinking_tokens_total=thinking_sum if all_split_present else None,
        output_tokens_total=output_sum if all_split_present else None,
        split_available_attempts=split_avail_attempts,
        split_coverage_pct=round(coverage, 2),
        avg_prompt_tokens_per_task=round(prompt_tot / denom, 2),
        avg_completion_tokens_per_task=round(completion_tot / denom, 2),
        avg_thinking_tokens_per_task=round(thinking_sum / denom, 2) if all_split_present else None,
        avg_output_tokens_per_task=round(output_sum / denom, 2) if all_split_present else None,
        avg_total_tokens_per_task=round(total_tok / denom, 2),
        avg_latency_s_per_task=round(latency_tot / denom, 4),
    )
    return summary, retry_overhead_tokens, round(retry_overhead_latency, 4), length_truncations


def compute_rq2_metrics(
    outcomes: Sequence[ReconstructedTaskOutcome],
    r0_majority_outcomes: dict[str, ReconstructedTaskOutcome] | None = None,
    model_size_map: dict[str, str] | None = None,
) -> RQ2Metrics:
    """Compute RQ2 dynamics, transitions, reliability, and true costs across all tasks."""
    n = len(outcomes)
    et_count = 0
    et_valid = 0
    et_correct = 0
    false_cons_pass = 0
    false_cons_fail = 0

    debate_act = 0
    debate_res = 0
    debate_rounds_sum = 0
    deadlock_cnt = 0

    t_imp = t_deg = t_uc = t_uw = 0

    total_retries = 0
    withdraw_calls = 0
    no_quorum_tasks = 0
    auditor_failed_tasks = 0

    all_calls: list[ModelCallRecord] = []
    calls_by_bucket: dict[str, list[ModelCallRecord]] = defaultdict(list)

    for out in outcomes:
        if out.early_terminated:
            et_count += 1
            if out.gt_verdict is not None and out.pred_verdict is not None:
                et_valid += 1
                if out.pred_verdict == out.gt_verdict:
                    et_correct += 1
                elif out.pred_verdict == Verdict.PASS:
                    false_cons_pass += 1
                else:
                    false_cons_fail += 1

        if out.entered_debate:
            debate_act += 1
            debate_rounds_sum += out.debate_rounds_used
            if out.stop_reason == StopReason.DEBATE_CONVERGENCE.value:
                debate_res += 1
            elif out.reached_auditor or out.stop_reason == "debate_deadlock_majority":
                deadlock_cnt += 1

        if out.stop_reason == StopReason.NO_QUORUM.value:
            no_quorum_tasks += 1
        elif out.stop_reason == StopReason.AUDITOR_FAILED.value:
            auditor_failed_tasks += 1

        # Transitions vs Round 0 fail-closed majority voting
        if r0_majority_outcomes and out.task_id in r0_majority_outcomes:
            base = r0_majority_outcomes[out.task_id]
            if (
                out.gt_verdict is not None
                and out.pred_verdict is not None
                and base.pred_verdict is not None
            ):
                base_ok = base.pred_verdict == out.gt_verdict
                cur_ok = out.pred_verdict == out.gt_verdict
                if not base_ok and cur_ok:
                    t_imp += 1
                elif base_ok and not cur_ok:
                    t_deg += 1
                elif base_ok and cur_ok:
                    t_uc += 1
                else:
                    t_uw += 1

        for call in out.calls:
            all_calls.append(call)
            total_retries += call.retry_count
            if call.is_withdraw:
                withdraw_calls += 1
            bucket = _infer_size_bucket(call, model_size_map=model_size_map)
            calls_by_bucket[bucket].append(call)

    cost_overall, retry_tok, retry_lat, truncs = _summarize_token_bucket(all_calls, n_tasks=n)
    cost_by_bucket = {
        b: _summarize_token_bucket(b_calls, n_tasks=n)[0]
        for b, b_calls in sorted(calls_by_bucket.items())
    }

    return RQ2Metrics(
        total_tasks=n,
        early_termination_count=et_count,
        early_termination_rate=round(et_count / n, 4) if n > 0 else 0.0,
        early_termination_accuracy=round(et_correct / et_valid, 4) if et_valid > 0 else None,
        false_consensus_total=false_cons_pass + false_cons_fail,
        false_consensus_pass=false_cons_pass,
        false_consensus_fail=false_cons_fail,
        debate_activated_count=debate_act,
        debate_activation_rate=round(debate_act / n, 4) if n > 0 else 0.0,
        debate_resolved_count=debate_res,
        debate_resolution_rate=round(debate_res / debate_act, 4) if debate_act > 0 else None,
        avg_debate_rounds=round(debate_rounds_sum / debate_act, 4) if debate_act > 0 else 0.0,
        deadlock_count=deadlock_cnt,
        deadlock_rate=round(deadlock_cnt / n, 4) if n > 0 else 0.0,
        transitions_improved=t_imp,
        transitions_degraded=t_deg,
        transitions_unchanged_correct=t_uc,
        transitions_unchanged_wrong=t_uw,
        total_retries=total_retries,
        systemic_withdraw_calls=withdraw_calls,
        no_quorum_tasks=no_quorum_tasks,
        auditor_failed_tasks=auditor_failed_tasks,
        length_truncations=truncs,
        cost_overall=cost_overall,
        cost_by_size_bucket=cost_by_bucket,
        retry_overhead_tokens=retry_tok,
        retry_overhead_latency_s=retry_lat,
    )


def evaluate_all_configurations(
    tasks: Sequence[ManifestTask],
    extended_records: dict[str, TaskRunRecord],
    judge_keys: Sequence[str],
    standalone_auditor_records: dict[str, TaskRunRecord] | None = None,
    model_size_map: dict[str, str] | None = None,
    min_quorum: int = 2,
    alpha: float = 0.05,
) -> FullEvaluationReport:
    """Reconstruct all 6 configs offline and compute full RQ1, RQ2, and exact McNemar report."""
    tasks_by_id = {t.task_id: t for t in tasks}
    reconstructed = reconstruct_all_configurations(
        tasks=tasks,
        extended_records=extended_records,
        judge_keys=judge_keys,
        standalone_auditor_records=standalone_auditor_records,
        min_quorum=min_quorum,
    )

    r0_maj = reconstructed.get("static_majority_r0")
    config_reports: dict[str, ConfigEvaluationReport] = {}

    for cfg_name, outcomes_map in reconstructed.items():
        outcomes_list = [outcomes_map[t.task_id] for t in tasks if t.task_id in outcomes_map]
        rq1_overall = compute_rq1_metrics(outcomes_list, tasks_by_id)

        by_bm: dict[str, list[ReconstructedTaskOutcome]] = defaultdict(list)
        for out in outcomes_list:
            by_bm[out.benchmark.value].append(out)
        rq1_by_bm = {
            bm: compute_rq1_metrics(bm_outs, tasks_by_id)
            for bm, bm_outs in sorted(by_bm.items())
        }

        rq2 = compute_rq2_metrics(
            outcomes_list,
            r0_majority_outcomes=r0_maj,
            model_size_map=model_size_map,
        )
        config_reports[cfg_name] = ConfigEvaluationReport(
            config_name=cfg_name,
            rq1_overall=rq1_overall,
            rq1_by_benchmark=rq1_by_bm,
            rq2=rq2,
        )

    # Pairwise exact McNemar comparing Pipeline Completa against every other configuration
    mcnemar_results: list[McNemarResult] = []
    if "pipeline_complete" in reconstructed:
        target = reconstructed["pipeline_complete"]
        for other_name, other_map in reconstructed.items():
            if other_name == "pipeline_complete":
                continue
            mcnemar_results.append(
                compute_exact_mcnemar(
                    outcomes_a=target,
                    outcomes_b=other_map,
                    config_a="pipeline_complete",
                    config_b=other_name,
                    alpha=alpha,
                )
            )

    return FullEvaluationReport(
        configs=config_reports,
        mcnemar_comparisons=mcnemar_results,
    )