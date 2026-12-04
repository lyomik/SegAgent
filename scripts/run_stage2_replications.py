#!/usr/bin/env python3
"""Run seed replications for the selected Stage 2 attention candidates."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / ".venv/bin/python"
MANIFEST = ROOT / "data/training_cache/metadata/cases.json"
LABELS = ROOT / "data/training_cache/labels"
ATTENTIONS = ("se", "eca", "ca")
SEEDS = (43, 44)


def run(command: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(f"COMMAND: {' '.join(command)}\n")
        handle.flush()
        subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, check=True)


def training_complete(run_json: Path) -> bool:
    return run_json.is_file() and json.loads(run_json.read_text(encoding="utf-8")).get("status") == "completed"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--attentions", nargs="+", choices=ATTENTIONS, default=list(ATTENTIONS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--skip-summary", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    for attention in args.attentions:
        for seed in args.seeds:
            run_id = f"20261102-segformer-{attention}-formal-seed{seed}"
            experiment = ROOT / f"experiments/stage2/segformer_{attention}/{run_id}"
            checkpoint = ROOT / f"checkpoints/stage2/segformer_{attention}/{run_id}/best.pt"
            destination = output / attention / f"seed{seed}"
            if not training_complete(experiment / "run.json"):
                run(
                    [
                        str(PYTHON),
                        "scripts/train.py",
                        "segformer",
                        "--run-id",
                        run_id,
                        "--seed",
                        str(seed),
                        "--experiment-stage",
                        "stage2",
                        "--attention-config",
                        f"configs/attention/{attention}.yaml",
                        "--manifest",
                        str(MANIFEST),
                        "--device",
                        "cuda",
                    ],
                    destination / "training.log",
                )
            run(
                [
                    str(PYTHON),
                    "scripts/inference.py",
                    "--model",
                    "segformer",
                    "--attention-config",
                    f"configs/attention/{attention}.yaml",
                    "--checkpoint",
                    str(checkpoint),
                    "--manifest",
                    str(MANIFEST),
                    "--split",
                    "validation",
                    "--output",
                    str(destination),
                    "--device",
                    "cuda",
                    "--slice-batch-size",
                    "4",
                ],
                destination / "inference.log",
            )
            run(
                [
                    str(PYTHON),
                    "scripts/evaluate.py",
                    "--predictions",
                    str(destination / "predictions"),
                    "--labels",
                    str(LABELS),
                    "--output",
                    str(destination / "evaluation"),
                    "--model",
                    f"segformer_{attention}",
                    "--run-id",
                    run_id,
                    "--manifest",
                    str(MANIFEST),
                    "--split",
                    "validation",
                ],
                destination / "evaluation.log",
            )

    if not args.skip_summary:
        run(
            [str(PYTHON), "scripts/summarize_stage2_replications.py", "--root", str(output)],
            output / "summary.log",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
