from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from src.pipeline.config import load_experiment_bundle
from src.pipeline.llm_client import MockLLMClient, VLLMClient
from src.pipeline.orchestrator import (
    PipelineOrchestrator,
    compact_checkpoint,
    load_manifest,
)
from src.pipeline.schemas import StageName


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run LLM-Multiagent-Oracle (v2.1) end-to-end or one (stage, model) batch at a time."
    )
    parser.add_argument(
        "--experiment",
        default="configs/experiment.yaml",
        help="Path to experiment YAML configuration.",
    )
    parser.add_argument(
        "--models",
        default=None,
        help="Optional override path to models.yaml.",
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help="Optional override path to input JSONL manifest.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional override path to output JSONL checkpoint.",
    )
    parser.add_argument(
        "--stage",
        default=None,
        choices=[
            "round_0",
            "debate_r1",
            "debate_r2",
            "debate_r3",
            "code_auditor",
            "standalone_auditor",
        ],
        help="Execute only a single stage (for sequential 1-model-in-VRAM scheduling on RTX 4090).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model key in models.yaml (required when --stage is set).",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use deterministic MockLLMClient instead of vLLM (offline local testing).",
    )
    parser.add_argument(
        "--retry-seed-step",
        type=int,
        default=0,
        help="Seed increment per retry (default 0 = fixed seed 33; set 1 if needed after smoke test).",
    )
    parser.add_argument(
        "--force-free",
        default="",
        help="Comma-separated model keys forced to free generation (JSON mode fallback).",
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Compact append-only checkpoint JSONL to 1 latest row per task_id at completion.",
    )
    return parser.parse_args(argv)


async def _run(args: argparse.Namespace) -> int:
    bundle = load_experiment_bundle(args.experiment, models_path=args.models)
    manifest_path = args.manifest or bundle.experiment.manifest_path
    output_path = args.output or bundle.experiment.output_path
    tasks = load_manifest(manifest_path)

    force_free = {k.strip() for k in args.force_free.split(",") if k.strip()}
    client = MockLLMClient() if args.mock else VLLMClient()
    orch = PipelineOrchestrator(
        bundle=bundle,
        client=client,
        retry_seed_step=args.retry_seed_step,
        force_free_generation_models=force_free,
    )

    try:
        if args.stage is not None:
            if not args.model:
                raise SystemExit("Error: --model is required when --stage is specified.")
            _, summary = await orch.run_stage_for_model(
                tasks=tasks,
                stage=StageName(args.stage),
                model_key=args.model,
                output_path=output_path,
            )
            print(summary.model_dump_json(indent=2))
        else:
            records = await orch.run_all(tasks=tasks, output_path=output_path)
            by_reason: dict[str, int] = {}
            for rec in records.values():
                key = rec.stop_reason.value
                by_reason[key] = by_reason.get(key, 0) + 1
            print(
                f"Completed {len(records)} tasks -> {output_path} | stop_reasons={by_reason}"
            )

        if args.compact and Path(output_path).exists():
            n_unique = compact_checkpoint(output_path)
            print(f"Compacted checkpoint {output_path} to {n_unique} unique task rows.")
    finally:
        await client.aclose()

    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return asyncio.run(_run(args))


if __name__ == "__main__":
    sys.exit(main())