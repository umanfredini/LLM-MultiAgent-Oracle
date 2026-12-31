from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.pipeline.config import load_experiment_bundle
from src.pipeline.metrics import evaluate_all_configurations
from src.pipeline.orchestrator import load_checkpoint, load_manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline reconstruction of all 6 v2.1 configs and RQ1/RQ2 + McNemar report."
    )
    parser.add_argument(
        "--experiment",
        default="configs/experiment.yaml",
        help="Path to experiment YAML configuration.",
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help="Optional override path to unified JSONL manifest.",
    )
    parser.add_argument(
        "--extended-run",
        default=None,
        help="Path to extended-run JSONL checkpoint (defaults to experiment.output_path).",
    )
    parser.add_argument(
        "--standalone-auditor",
        default=None,
        help="Optional path to Standalone Code Auditor JSONL checkpoint (Config 6).",
    )
    parser.add_argument(
        "--out-report",
        default="runs/evaluation_report.json",
        help="Output path for full JSON evaluation report.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Significance level for exact two-sided McNemar test (default 0.05).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    bundle = load_experiment_bundle(args.experiment)

    manifest_path = args.manifest or bundle.experiment.manifest_path
    extended_path = args.extended_run or bundle.experiment.output_path

    tasks = load_manifest(manifest_path)
    extended_records = load_checkpoint(extended_path)
    standalone_records = (
        load_checkpoint(args.standalone_auditor) if args.standalone_auditor else None
    )

    model_size_map = {
        k: cfg.size_bucket for k, cfg in bundle.models.models.items()
    }

    report = evaluate_all_configurations(
        tasks=tasks,
        extended_records=extended_records,
        judge_keys=bundle.experiment.judge_keys,
        standalone_auditor_records=standalone_records,
        model_size_map=model_size_map,
        min_quorum=bundle.experiment.min_quorum,
        alpha=args.alpha,
    )

    out_path = Path(args.out_report)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    # Compact console summary table
    header = (
        f"{'Config':<32} | {'Valid':>5} | {'Acc':>6} | {'MCC':>6} | {'F1':>6} | "
        f"{'OGap':>4} | {'ET%':>5} | {'AvgTok':>8} | {'Trunc':>5}"
    )
    print(header)
    print("-" * len(header))
    for name, rep in report.configs.items():
        r1 = rep.rq1_overall
        r2 = rep.rq2
        print(
            f"{name:<32} | {r1.valid_tasks:>5} | {r1.accuracy:>6.3f} | {r1.mcc:>6.3f} | "
            f"{r1.f1_score:>6.3f} | {r1.oracle_gap_count:>4} | {r2.early_termination_rate*100:>5.1f} | "
            f"{r2.cost_overall.avg_total_tokens_per_task:>8.1f} | {r2.length_truncations:>5}"
        )

    if report.mcnemar_comparisons:
        print("\nExact McNemar vs. pipeline_complete:")
        for mc in report.mcnemar_comparisons:
            sig = "*" if mc.significant_at_alpha else ""
            print(
                f"  vs {mc.config_b:<30} n={mc.common_valid_tasks:>3} "
                f"(b={mc.a_correct_b_wrong}, c={mc.a_wrong_b_correct}) p={mc.p_value:.4f} {sig}"
            )

    print(f"\nFull report saved to: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())