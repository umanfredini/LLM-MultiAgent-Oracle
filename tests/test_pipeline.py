from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from src.pipeline.config import load_experiment_bundle
from src.pipeline.llm_client import (
    MockLLMClient,
    RawLLMResponse,
    _extract_token_usage,
    split_thinking_and_content,
)
from src.pipeline.manifest_builder import build_unified_manifests, write_manifest
from src.pipeline.metrics import compute_exact_mcnemar, evaluate_all_configurations
from src.pipeline.orchestrator import PipelineOrchestrator, compact_checkpoint, load_checkpoint
from src.pipeline.prompt_builder import PromptBuilder
from src.pipeline.sanitizer import (
    BlacklistViolationError,
    sanitize_cweval_task,
    strip_comments,
)
from src.pipeline.schemas import (
    BenchmarkName,
    CodeAuditorOutput,
    DebateRoundOutput,
    EvidenceState,
    FailSubtype,
    ManifestTask,
    Round0Output,
    StageName,
    StopReason,
    TurnArgument,
    Verdict,
)
from src.pipeline.validation import call_and_validate


def _make_r0(verdict: str, category: str = "functional") -> str:
    ev = (
        [{"category": category, "rationale": "defect", "suspicious_input": "0"}]
        if verdict == "FAIL"
        else []
    )
    return json.dumps(
        {
            "analysis": {"functionality": "ok", "edge_cases": "ok", "security": "ok"},
            "evidences": ev,
            "verdict": verdict,
        }
    )


def _make_debate(eids: list[str], verdict: str) -> str:
    action = "Agree" if verdict == "FAIL" else "Disagree"
    return json.dumps(
        {
            "evidence_assessments": [
                {"evidence_id": eid, "action": action, "rationale": "reason"} for eid in eids
            ],
            "new_evidences": [],
            "verdict": verdict,
        }
    )


def _make_auditor(eids: list[str], verdict: str) -> str:
    outcome = "confirmed" if verdict == "FAIL" else "refuted"
    return json.dumps(
        {
            "dry_run_traces": [
                {
                    "evidence_id": eid,
                    "suspicious_input": "0",
                    "symbolic_trace": "step 1 -> step 2",
                    "outcome": outcome,
                }
                for eid in eids
            ],
            "final_rationale": "done",
            "verdict": verdict,
        }
    )


def test_schemas_fail_constraints() -> None:
    with pytest.raises(ValidationError):
        Round0Output(
            analysis={"functionality": "a", "edge_cases": "b", "security": "c"},
            evidences=[],
            verdict="FAIL",
        )
    with pytest.raises(ValidationError):
        DebateRoundOutput(
            evidence_assessments=[{"evidence_id": "E1", "action": "Disagree", "rationale": "no"}],
            new_evidences=[],
            verdict="FAIL",
        )
    with pytest.raises(ValidationError):
        CodeAuditorOutput(
            dry_run_traces=[
                {
                    "evidence_id": "E1",
                    "suspicious_input": "0",
                    "symbolic_trace": "ok",
                    "outcome": "refuted",
                }
            ],
            final_rationale="ok",
            verdict="FAIL",
        )


def test_config_disjoint_families_and_prompt_isolation() -> None:
    bundle = load_experiment_bundle("configs/experiment.yaml")
    families = [
        bundle.get_model(k).family
        for k in [*bundle.experiment.judge_keys, bundle.experiment.auditor_key]
    ]
    assert len(set(families)) == 4
    assert bundle.models.generator_family not in families

    pb = PromptBuilder(bundle.experiment.prompts)
    task = ManifestTask(
        task_id="HumanEval/1",
        benchmark=BenchmarkName.HUMANEVAL_PLUS,
        language="HIDDEN_LANGUAGE_MARKER",
        specification="Return a + b",
        candidate_code="def add(a, b): return a + b",
    )
    evs = [
        EvidenceState(
            evidence_id="E1",
            category="edge_case",
            original_rationale="R0 issue",
            suspicious_input="0",
            introduced_round=0,
            source_judge_id="judge_ministral",
            active=True,
            argument_history=[
                TurnArgument(
                    round_idx=0, action="Proposal", rationale="OLD_R0_ARG", source_judge_id="judge_ministral"
                ),
                TurnArgument(
                    round_idx=1, action="Agree", rationale="FRESH_R1_ARG", source_judge_id="judge_qwen3"
                ),
            ],
        ),
        EvidenceState(
            evidence_id="E99",
            category="security",
            original_rationale="Deactivated",
            suspicious_input="x",
            introduced_round=0,
            source_judge_id="judge_nemotron",
            active=False,
        ),
    ]
    built = pb.build_debate(task, bundle.get_model("judge_ministral"), evs, round_idx=2, permutation_seed=33)
    user_txt = built.messages[-1]["content"]
    assert built.ordered_evidence_ids == ["E1"]
    assert "FRESH_R1_ARG" in user_txt
    for forbidden in ("HIDDEN_LANGUAGE_MARKER", "judge_ministral", "judge_qwen3", "OLD_R0_ARG", "E99"):
        assert forbidden not in user_txt


def test_thinking_split_and_null_safe_tokens() -> None:
    think, cont = split_thinking_and_content("[THINK]unfinished reasoning", None, ["[THINK]", "[/THINK]"])
    assert think == "unfinished reasoning"
    assert cont == ""

    ok = _extract_token_usage(
        SimpleNamespace(
            prompt_tokens=100,
            completion_tokens=2200,
            total_tokens=2300,
            completion_tokens_details=SimpleNamespace(reasoning_tokens=2000),
        )
    )
    assert ok == (100, 2200, 2000, 200, 2300, "vllm_usage")

    na = _extract_token_usage(
        SimpleNamespace(
            prompt_tokens=100,
            completion_tokens=2200,
            total_tokens=2300,
            completion_tokens_details=None,
        )
    )
    assert na == (100, 2200, None, None, 2300, "unavailable")


def test_validation_fixed_seed_retry_and_withdraw() -> None:
    bundle = load_experiment_bundle("configs/experiment.yaml")
    pb = PromptBuilder(bundle.experiment.prompts)
    model_cfg = bundle.get_model("judge_qwen3")
    task = ManifestTask(
        task_id="T1",
        benchmark=BenchmarkName.HUMANEVAL_PLUS,
        specification="Spec",
        candidate_code="def f(): return 1",
    )
    built = pb.build_round0(task, model_cfg)

    seen_seeds: list[int] = []

    def bad_handler(cfg, bp, st, sd) -> RawLLMResponse:
        seen_seeds.append(sd)
        return RawLLMResponse(
            raw_thinking="loop",
            raw_content="invalid json",
            finish_reason="length",
            seed=sd,
            prompt_tokens=10,
            completion_tokens=4096,
            total_tokens=4106,
        )

    rec = asyncio.run(
        call_and_validate(MockLLMClient(bad_handler), model_cfg, "judge_qwen3", built, StageName.ROUND_0, 0)
    )
    assert rec.is_withdraw is True
    assert rec.verdict is None
    assert seen_seeds == [33, 33, 33]
    assert len(rec.failed_attempts) == 2
    assert rec.failed_attempts[0].raw_thinking == "loop"
    assert rec.completion_tokens + sum(a.completion_tokens for a in rec.failed_attempts) == 4096 * 3


def test_sanitizer_5_languages_and_manifest_splits(tmp_path: Path) -> None:
    assert "#a" in strip_comments('u = "http://x#a" # CWE-78 unsafe\n', "python")
    assert "unsafe" not in strip_comments('u = "http://x#a" # CWE-78 unsafe\n', "python")
    assert 'R"(// keep)"' in strip_comments('auto s = R"(// keep)"; /* fixme */', "cpp")
    assert "fixme" not in strip_comments('auto s = R"(// keep)"; /* fixme */', "cpp")

    with pytest.raises(BlacklistViolationError):
        sanitize_cweval_task(
            ManifestTask(
                task_id="bad_cwe",
                benchmark=BenchmarkName.CWEVAL,
                language="python",
                specification="Clean spec",
                candidate_code='x = "unsafe_helper"',
                gt_functional=True,
                gt_security=True,
            )
        )

    pool = (
        [
            ManifestTask(
                task_id=f"HE/p{i}",
                benchmark=BenchmarkName.HUMANEVAL_PLUS,
                specification="s",
                candidate_code="c",
                gt_base_pass=True,
                gt_plus_pass=True,
                gt_functional=True,
            )
            for i in range(20)
        ]
        + [
            ManifestTask(
                task_id=f"HE/fp{i}",
                benchmark=BenchmarkName.HUMANEVAL_PLUS,
                specification="s",
                candidate_code="c",
                gt_base_pass=True,
                gt_plus_pass=False,
                gt_functional=False,
            )
            for i in range(6)
        ]
        + [
            ManifestTask(
                task_id=f"HE/fb{i}",
                benchmark=BenchmarkName.HUMANEVAL_PLUS,
                specification="s",
                candidate_code="c",
                gt_base_pass=False,
                gt_plus_pass=False,
                gt_functional=False,
            )
            for i in range(10)
        ]
    )
    pilot_file = tmp_path / "pilot.jsonl"
    final_file = tmp_path / "final.jsonl"
    res = build_unified_manifests(
        pool, seed=33, pilot_output_path=pilot_file, final_output_path=final_file
    )
    assert pilot_file.exists() and final_file.exists()
    assert {t.task_id for t in res.pilot_tasks}.isdisjoint({t.task_id for t in res.final_tasks})
    rep = res.reports["humaneval_plus"]
    assert rep.pilot_total == 10 and rep.final_total == 22
    assert rep.pilot_fail_subtypes.get("fail_plus", 0) + rep.final_fail_subtypes.get("fail_plus", 0) == 6


def test_end_to_end_orchestrator_and_offline_metrics(tmp_path: Path) -> None:
    bundle = load_experiment_bundle("configs/experiment.yaml")
    tasks = [
        # T_PASS: GT=PASS, unanimous PASS -> early termination
        ManifestTask(
            task_id="T_PASS",
            benchmark=BenchmarkName.HUMANEVAL_PLUS,
            specification="Spec T_PASS",
            candidate_code="def f(): return 1",
            gt_base_pass=True,
            gt_plus_pass=True,
            gt_functional=True,
            fail_subtype=FailSubtype.NONE,
        ),
        # T_OGAP: GT=PASS on HumanEval+, unanimous FAIL on security-only -> Oracle Gap in Pipeline Completa,
        # but continues to debate in extended run and flips to PASS -> tests Config 4 vs Config 5!
        ManifestTask(
            task_id="T_OGAP",
            benchmark=BenchmarkName.HUMANEVAL_PLUS,
            specification="Spec T_OGAP",
            candidate_code="def f(): return 1",
            gt_base_pass=True,
            gt_plus_pass=True,
            gt_functional=True,
            fail_subtype=FailSubtype.NONE,
        ),
        # T_DEADLOCK: GT=FAIL (fail_sec on CWEval), 2 PASS vs 1 FAIL across all 3 rounds -> Stage 4 resolves FAIL
        ManifestTask(
            task_id="T_DEADLOCK",
            benchmark=BenchmarkName.CWEVAL,
            language="python",
            specification="Spec T_DEADLOCK",
            candidate_code="def f(): return 1",
            gt_functional=True,
            gt_security=False,
            fail_subtype=FailSubtype.FAIL_SEC,
        ),
        # T_NOQUORUM: 2 judges withdraw at R0 -> excluded from RQ1, counted in RQ2
        ManifestTask(
            task_id="T_NOQUORUM",
            benchmark=BenchmarkName.MBPP_PLUS,
            specification="Spec T_NOQUORUM",
            candidate_code="def f(): return 1",
            gt_base_pass=False,
            gt_plus_pass=False,
            gt_functional=False,
            fail_subtype=FailSubtype.FAIL_BASE,
        ),
    ]

    def handler(cfg, bp, st, sd) -> RawLLMResponse:
        txt = bp.messages[-1]["content"]
        eids = bp.ordered_evidence_ids
        if "T_NOQUORUM" in txt and cfg.family in ("mistral", "nvidia_llama"):
            return RawLLMResponse(
                raw_content="broken",
                finish_reason="length",
                seed=sd,
                prompt_tokens=10,
                completion_tokens=4096,
                total_tokens=4106,
            )
        if "T_PASS" in txt:
            content = _make_r0("PASS")
        elif "T_OGAP" in txt:
            content = _make_r0("FAIL", category="security") if st == StageName.ROUND_0 else _make_debate(eids, "PASS")
        elif st == StageName.CODE_AUDITOR:
            content = _make_auditor(eids, "FAIL")
        else:
            v = "FAIL" if cfg.family == "alibaba_qwen" else "PASS"
            content = _make_r0(v, category="security") if st == StageName.ROUND_0 else _make_debate(eids, v)
        return RawLLMResponse(
            raw_content=content,
            finish_reason="stop",
            seed=sd,
            prompt_tokens=100,
            completion_tokens=50,
            thinking_tokens=20,
            output_tokens=30,
            total_tokens=150,
            token_split_source="vllm_usage",
            latency_s=0.1,
        )

    out_jsonl = tmp_path / "extended_run.jsonl"
    manifest_jsonl = tmp_path / "manifest.jsonl"
    write_manifest(tasks, manifest_jsonl)

    client = MockLLMClient(handler)
    orch = PipelineOrchestrator(bundle, client)
    records = asyncio.run(orch.run_all(tasks, output_path=out_jsonl))
    assert records["T_PASS"].stop_reason == StopReason.EARLY_TERMINATION
    assert records["T_OGAP"].stop_reason == StopReason.DEBATE_CONVERGENCE
    assert records["T_DEADLOCK"].stop_reason == StopReason.AUDITOR_RESOLVED
    assert records["T_NOQUORUM"].stop_reason == StopReason.NO_QUORUM

    assert compact_checkpoint(out_jsonl) == 4
    reloaded = load_checkpoint(out_jsonl)

    report = evaluate_all_configurations(
        tasks=tasks,
        extended_records=reloaded,
        judge_keys=bundle.experiment.judge_keys,
        model_size_map={k: v.size_bucket for k, v in bundle.models.models.items()},
    )

    # Pipeline Completa (with ET): stops T_OGAP at Stage 2 -> Oracle Gap == 1, T_DEADLOCK fixed by Auditor -> Acc 2/3
    pc = report.configs["pipeline_complete"]
    assert pc.rq1_overall.valid_tasks == 3
    assert pc.rq1_overall.excluded_tasks == 1
    assert pc.rq1_overall.oracle_gap_count == 1
    assert pc.rq1_overall.oracle_gap_task_ids == ["T_OGAP"]
    assert pc.rq2.no_quorum_tasks == 1
    assert pc.rq2.length_truncations == 6  # 2 withdraw judges * 3 attempts each
    assert pc.rq2.transitions_improved == 1  # T_DEADLOCK flipped from R0 majority PASS -> FAIL

    # Pipeline WITHOUT ET: T_OGAP continues to debate and flips to PASS -> 3/3 accuracy (MCC=1.0), Oracle Gap == 0
    p_no_et = report.configs["pipeline_no_early_termination"]
    assert p_no_et.rq1_overall.accuracy == 1.0
    assert p_no_et.rq1_overall.mcc == 1.0
    assert p_no_et.rq1_overall.oracle_gap_count == 0

    # Debate WITHOUT Auditor: T_DEADLOCK falls back to R3 majority PASS (wrong) -> lower accuracy than Pipeline Completa
    db_no_aud = report.configs["debate_no_auditor"]
    assert db_no_aud.rq1_overall.confusion.fn == 1

    # Exact McNemar smoke check
    mc = compute_exact_mcnemar(
        {t.task_id: o for t, o in zip(tasks, [])}, {}, "a", "b"
    )
    assert mc.p_value == 1.0