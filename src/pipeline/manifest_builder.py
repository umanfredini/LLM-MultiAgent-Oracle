from __future__ import annotations

import hashlib
import random
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from src.pipeline.sanitizer import DEFAULT_BLACKLIST, sanitize_task_if_needed
from src.pipeline.schemas import BenchmarkName, DatasetSplit, FailSubtype, ManifestTask, Verdict


class BenchmarkSplitReport(BaseModel):
    """Audit summary of deterministic stratified 50/50 sampling for one benchmark."""

    model_config = ConfigDict(extra="forbid")

    benchmark: BenchmarkName
    pool_total: int = Field(..., ge=0)
    pool_pass: int = Field(..., ge=0)
    pool_fail: int = Field(..., ge=0)
    pool_fail_subtypes: dict[str, int] = Field(default_factory=dict)

    pilot_total: int = Field(..., ge=0)
    pilot_pass: int = Field(..., ge=0)
    pilot_fail: int = Field(..., ge=0)
    pilot_fail_subtypes: dict[str, int] = Field(default_factory=dict)

    final_total: int = Field(..., ge=0)
    final_pass: int = Field(..., ge=0)
    final_fail: int = Field(..., ge=0)
    final_fail_subtypes: dict[str, int] = Field(default_factory=dict)

    downscaled_symmetrically: bool = Field(default=False)
    seed: int = Field(default=33)


class UnifiedManifestResult(BaseModel):
    """Result bundle holding disjoint pilot and final manifests with full sampling reports."""

    model_config = ConfigDict(extra="forbid")

    pilot_tasks: list[ManifestTask] = Field(default_factory=list)
    final_tasks: list[ManifestTask] = Field(default_factory=list)
    reports: dict[str, BenchmarkSplitReport] = Field(default_factory=dict)


def _derive_seed(base_seed: int, *parts: str | int) -> int:
    raw = "|".join([str(base_seed), *(str(p) for p in parts)]).encode("utf-8")
    digest = hashlib.sha256(raw).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def classify_fail_subtype(task: ManifestTask) -> FailSubtype:
    """
    Determine FailSubtype consistently with v2.1 Section 5:
    - EvalPlus: FAIL_PLUS (base=True, plus=False) > FAIL_BASE (base=False);
    - CWEval: FAIL_SEC (func=True, sec=False) > FAIL_FUNC / FAIL_BOTH.
    """
    if task.fail_subtype is not None:
        return task.fail_subtype

    verdict = task.gt_verdict
    if verdict is None:
        raise ValueError(f"Task '{task.task_id}' has no ground-truth verdict (gt_verdict is None).")
    if verdict == Verdict.PASS:
        return FailSubtype.NONE

    if task.benchmark == BenchmarkName.CWEVAL:
        if task.gt_functional is True and task.gt_security is False:
            return FailSubtype.FAIL_SEC
        if task.gt_functional is False and task.gt_security is True:
            return FailSubtype.FAIL_FUNC
        return FailSubtype.FAIL_BOTH

    # EvalPlus (HumanEval+, MBPP+)
    if task.gt_base_pass is True and task.gt_plus_pass is False:
        return FailSubtype.FAIL_PLUS
    return FailSubtype.FAIL_BASE


def _priority_order_fails(
    fail_tasks: list[ManifestTask],
    benchmark: BenchmarkName,
    seed: int,
) -> list[ManifestTask]:
    """
    Order FAIL tasks by v2.1 priority tiers, shuffling deterministically within each tier:
    - EvalPlus: FAIL_PLUS first, then FAIL_BASE (then any other FAIL);
    - CWEval: FAIL_SEC first, then FAIL_FUNC / FAIL_BOTH (then any other FAIL).
    """
    if benchmark == BenchmarkName.CWEVAL:
        tier_order = [FailSubtype.FAIL_SEC, FailSubtype.FAIL_FUNC, FailSubtype.FAIL_BOTH]
    else:
        tier_order = [FailSubtype.FAIL_PLUS, FailSubtype.FAIL_BASE]

    buckets: dict[FailSubtype, list[ManifestTask]] = {st: [] for st in tier_order}
    other: list[ManifestTask] = []

    for task in sorted(fail_tasks, key=lambda t: t.task_id):
        st = classify_fail_subtype(task)
        if st in buckets:
            buckets[st].append(task)
        else:
            other.append(task)

    ordered: list[ManifestTask] = []
    for st in tier_order:
        items = buckets[st]
        rng = random.Random(_derive_seed(seed, benchmark.value, "fail_tier", st.value))
        rng.shuffle(items)
        ordered.extend(items)

    if other:
        rng_other = random.Random(_derive_seed(seed, benchmark.value, "fail_tier", "other"))
        rng_other.shuffle(other)
        ordered.extend(other)

    return ordered


def _count_fail_subtypes(tasks: Sequence[ManifestTask]) -> dict[str, int]:
    counter = Counter(
        classify_fail_subtype(t).value for t in tasks if t.gt_verdict == Verdict.FAIL
    )
    return dict(sorted(counter.items()))


def build_stratified_splits(
    tasks: Sequence[ManifestTask],
    benchmark: BenchmarkName,
    pilot_size: int = 10,
    final_target_size: int | None = 110,
    seed: int = 33,
    sanitize_cweval: bool = True,
    blacklist: Sequence[str] = DEFAULT_BLACKLIST,
    allowed_code_patterns: Sequence[str] = (),
) -> tuple[list[ManifestTask], list[ManifestTask], BenchmarkSplitReport]:
    """
    Build strictly disjoint, 50/50 PASS/FAIL pilot and final splits for a single benchmark
    using deterministic seed=33 and v2.1 priority tiers (FAIL-plus on EvalPlus, FAIL-sec on CWEval).
    Applies symmetric downscaling automatically if available PASS or FAIL pool is below target.
    """
    if pilot_size < 0 or pilot_size % 2 != 0:
        raise ValueError(f"pilot_size must be a non-negative even integer, got {pilot_size}.")
    if final_target_size is not None and (final_target_size < 0 or final_target_size % 2 != 0):
        raise ValueError(
            f"final_target_size must be None or a non-negative even integer, got {final_target_size}."
        )

    # Filter to benchmark, check unique task_ids, normalize fail_subtype, sanitize CWEval
    seen_ids: set[str] = set()
    normalized: list[ManifestTask] = []
    for raw_task in tasks:
        if raw_task.benchmark != benchmark:
            continue
        if raw_task.task_id in seen_ids:
            raise ValueError(f"Duplicate task_id '{raw_task.task_id}' in benchmark '{benchmark.value}'.")
        seen_ids.add(raw_task.task_id)

        if raw_task.gt_verdict is None:
            raise ValueError(
                f"Task '{raw_task.task_id}' is missing ground-truth labels (gt_verdict is None)."
            )

        task = raw_task
        if sanitize_cweval and benchmark == BenchmarkName.CWEVAL:
            task = sanitize_task_if_needed(
                task,
                blacklist=blacklist,
                allowed_code_patterns=allowed_code_patterns,
                enforce_blacklist=True,
            )

        subtype = classify_fail_subtype(task)
        if task.fail_subtype != subtype:
            task = task.model_copy(update={"fail_subtype": subtype})
        normalized.append(task)

    pass_pool = sorted(
        (t for t in normalized if t.gt_verdict == Verdict.PASS),
        key=lambda t: t.task_id,
    )
    fail_pool = [t for t in normalized if t.gt_verdict == Verdict.FAIL]

    rng_pass = random.Random(_derive_seed(seed, benchmark.value, "pass_pool"))
    rng_pass.shuffle(pass_pool)
    prioritized_fails = _priority_order_fails(fail_pool, benchmark=benchmark, seed=seed)

    # Compute symmetric 50/50 quotas
    max_per_class = min(len(pass_pool), len(fail_pool))
    req_pilot_per_class = pilot_size // 2
    pilot_per_class = min(req_pilot_per_class, max_per_class)
    rem_per_class = max_per_class - pilot_per_class

    if final_target_size is None:
        final_per_class = rem_per_class
        downscaled = pilot_per_class < req_pilot_per_class
    else:
        req_final_per_class = final_target_size // 2
        final_per_class = min(req_final_per_class, rem_per_class)
        downscaled = (pilot_per_class < req_pilot_per_class) or (
            final_per_class < req_final_per_class
        )

    total_per_class = pilot_per_class + final_per_class
    selected_pass = pass_pool[:total_per_class]
    selected_fail = prioritized_fails[:total_per_class]

    # Shuffle selected class pools deterministically before splitting pilot vs final
    # so pilot receives a representative share of priority FAIL subtypes without starving final
    rng_split_pass = random.Random(_derive_seed(seed, benchmark.value, "split_pass"))
    rng_split_pass.shuffle(selected_pass)
    rng_split_fail = random.Random(_derive_seed(seed, benchmark.value, "split_fail"))
    rng_split_fail.shuffle(selected_fail)

    pilot_tasks = sorted(
        [
            *(t.model_copy(update={"split": DatasetSplit.PILOT}) for t in selected_pass[:pilot_per_class]),
            *(t.model_copy(update={"split": DatasetSplit.PILOT}) for t in selected_fail[:pilot_per_class]),
        ],
        key=lambda t: t.task_id,
    )
    final_tasks = sorted(
        [
            *(t.model_copy(update={"split": DatasetSplit.FINAL}) for t in selected_pass[pilot_per_class:]),
            *(t.model_copy(update={"split": DatasetSplit.FINAL}) for t in selected_fail[pilot_per_class:]),
        ],
        key=lambda t: t.task_id,
    )

    # Hard safety invariants: disjointness and exact 50/50 balance
    pilot_ids = {t.task_id for t in pilot_tasks}
    final_ids = {t.task_id for t in final_tasks}
    assert pilot_ids.isdisjoint(final_ids), "Pilot and final splits must be strictly disjoint."
    assert len(pilot_tasks) == 2 * pilot_per_class
    assert len(final_tasks) == 2 * final_per_class

    report = BenchmarkSplitReport(
        benchmark=benchmark,
        pool_total=len(normalized),
        pool_pass=len(pass_pool),
        pool_fail=len(fail_pool),
        pool_fail_subtypes=_count_fail_subtypes(fail_pool),
        pilot_total=len(pilot_tasks),
        pilot_pass=pilot_per_class,
        pilot_fail=pilot_per_class,
        pilot_fail_subtypes=_count_fail_subtypes(pilot_tasks),
        final_total=len(final_tasks),
        final_pass=final_per_class,
        final_fail=final_per_class,
        final_fail_subtypes=_count_fail_subtypes(final_tasks),
        downscaled_symmetrically=downscaled,
        seed=seed,
    )
    return pilot_tasks, final_tasks, report


def write_manifest(tasks: Sequence[ManifestTask], path: str | Path) -> Path:
    """Serialize ManifestTask sequence as unified JSONL."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for task in tasks:
            f.write(task.model_dump_json() + "\n")
        f.flush()
    return out_path


def build_unified_manifests(
    all_tasks: Sequence[ManifestTask],
    seed: int = 33,
    evalplus_pilot_size: int = 10,
    evalplus_final_target: int = 110,
    cweval_pilot_size: int = 10,
    cweval_final_target: int | None = None,
    pilot_output_path: str | Path | None = None,
    final_output_path: str | Path | None = None,
    allowed_code_patterns: Sequence[str] = (),
) -> UnifiedManifestResult:
    """
    Build unified disjoint pilot and final manifests across all benchmarks present in all_tasks
    according to v2.1 Section 5 (HumanEval+, MBPP+, CWEval).
    """
    present = {t.benchmark for t in all_tasks}
    benchmark_order = [
        BenchmarkName.HUMANEVAL_PLUS,
        BenchmarkName.MBPP_PLUS,
        BenchmarkName.CWEVAL,
    ]

    pilot_all: list[ManifestTask] = []
    final_all: list[ManifestTask] = []
    reports: dict[str, BenchmarkSplitReport] = {}

    for bm in benchmark_order:
        if bm not in present:
            continue
        is_cweval = bm == BenchmarkName.CWEVAL
        p_tasks, f_tasks, rep = build_stratified_splits(
            tasks=all_tasks,
            benchmark=bm,
            pilot_size=cweval_pilot_size if is_cweval else evalplus_pilot_size,
            final_target_size=cweval_final_target if is_cweval else evalplus_final_target,
            seed=seed,
            sanitize_cweval=True,
            allowed_code_patterns=allowed_code_patterns,
        )
        pilot_all.extend(p_tasks)
        final_all.extend(f_tasks)
        reports[bm.value] = rep

    if pilot_output_path is not None:
        write_manifest(pilot_all, pilot_output_path)
    if final_output_path is not None:
        write_manifest(final_all, final_output_path)

    return UnifiedManifestResult(
        pilot_tasks=pilot_all,
        final_tasks=final_all,
        reports=reports,
    )