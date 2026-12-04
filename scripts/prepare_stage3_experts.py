#!/usr/bin/env python3
"""Generate and validate aligned mask/probability outputs for locked experts."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / ".venv/bin/python"
DEFAULT_EXPERTS = ROOT / "configs/experts/stage3_experts.yaml"
DEFAULT_MANIFEST = ROOT / "data/training_cache/metadata/cases.json"
WEEK04 = ROOT / "docs/todo/week04.md"


def read_experts(path: Path) -> list[dict[str, Any]]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    experts = payload.get("experts") if isinstance(payload, dict) else None
    if not isinstance(experts, list) or len(experts) != 4:
        raise ValueError("Exactly four experts are required")
    return experts


def run_inference(
    expert: dict[str, Any], output: Path, manifest: Path, case_limit: int, device: str
) -> None:
    command = [
        str(PYTHON),
        "scripts/inference.py",
        "--model",
        str(expert["model"]),
        "--checkpoint",
        str(ROOT / str(expert["checkpoint"])),
        "--manifest",
        str(manifest),
        "--split",
        "validation",
        "--output",
        str(output),
        "--device",
        device,
        "--slice-batch-size",
        "4",
        "--case-limit",
        str(case_limit),
        "--save-probabilities",
    ]
    if expert.get("attention_config"):
        command.extend(("--attention-config", str(ROOT / str(expert["attention_config"]))))
    log_path = output / "inference.log"
    output.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(f"COMMAND: {' '.join(command)}\n")
        handle.flush()
        subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, check=True)


def validate(experts: list[dict[str, Any]], output: Path) -> dict[str, Any]:
    expert_roots = {str(expert["name"]): output / f"expert_{expert['id']}_{expert['name']}" for expert in experts}
    case_sets = {
        name: {path.name.removesuffix(".nii.gz") for path in (root / "probabilities").glob("*.nii.gz")}
        for name, root in expert_roots.items()
    }
    reference_cases = next(iter(case_sets.values()))
    if not reference_cases or any(cases != reference_cases for cases in case_sets.values()):
        raise RuntimeError(f"Expert probability case IDs differ: {case_sets}")

    rows: list[dict[str, Any]] = []
    for case_id in sorted(reference_cases):
        reference_shape: tuple[int, ...] | None = None
        reference_affine: np.ndarray | None = None
        for expert in experts:
            name = str(expert["name"])
            root = expert_roots[name]
            mask_image = nib.load(root / "predictions" / f"{case_id}.nii.gz")
            probability_image = nib.load(root / "probabilities" / f"{case_id}.nii.gz")
            mask = np.asarray(mask_image.dataobj, dtype=np.uint8)
            probability = np.asarray(probability_image.dataobj, dtype=np.float32)
            if reference_shape is None:
                reference_shape = mask.shape
                reference_affine = mask_image.affine
            if (
                mask.shape != reference_shape
                or probability.shape != reference_shape
                or not np.allclose(mask_image.affine, reference_affine)
                or not np.allclose(probability_image.affine, reference_affine)
            ):
                raise RuntimeError(f"Geometry mismatch for {case_id}: {name}")
            if not np.isfinite(probability).all() or probability.min() < 0 or probability.max() > 1:
                raise RuntimeError(f"Invalid probability range for {case_id}: {name}")
            # torch.argmax resolves an exact two-class tie to channel 0 (background).
            if not np.array_equal(mask, probability > 0.5):
                raise RuntimeError(f"Mask/probability threshold mismatch for {case_id}: {name}")
            rows.append(
                {
                    "case_id": case_id,
                    "expert_id": int(expert["id"]),
                    "expert": name,
                    "shape": "x".join(str(value) for value in reference_shape),
                    "probability_min": float(probability.min()),
                    "probability_max": float(probability.max()),
                    "mask": str((root / "predictions" / f"{case_id}.nii.gz").relative_to(ROOT)),
                    "probability": str(
                        (root / "probabilities" / f"{case_id}.nii.gz").relative_to(ROOT)
                    ),
                }
            )
    with (output / "prediction_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return {
        "status": "passed",
        "created_at": datetime.now(UTC).isoformat(),
        "experts": len(experts),
        "cases": len(reference_cases),
        "files_validated": len(rows) * 2,
        "checks": [
            "matching_case_ids",
            "matching_shapes",
            "matching_affines",
            "finite_probability_range_0_1",
            "foreground_softmax_strict_threshold_0_5_matches_argmax_tie_rule",
        ],
    }


def update_week04(output: Path) -> None:
    text = WEEK04.read_text(encoding="utf-8")
    completed = (
        "以相同推論指令產生小批次結果。",
        "確認四組機率圖位於相同座標與數值尺度。",
        "第三階段可直接讀取四組機率圖與遮罩。",
    )
    for item in completed:
        text = text.replace(f"- [ ] {item}", f"- [x] {item}")
    marker = "<!-- stage3-expert-smoke:start -->"
    end = "<!-- stage3-expert-smoke:end -->"
    block = "\n".join(
        (
            marker,
            "## 第三階段 expert 輸出驗收（自動產生）",
            "",
            f"小批次機率圖與遮罩：`{output.relative_to(ROOT)}`。",
            end,
        )
    )
    if marker in text:
        before, rest = text.split(marker, 1)
        _, after = rest.split(end, 1)
        text = before.rstrip() + "\n\n" + block + after
    else:
        text = text.rstrip() + "\n\n" + block + "\n"
    WEEK04.write_text(text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experts", type=Path, default=DEFAULT_EXPERTS)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case-limit", type=int, default=3)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    experts = read_experts(args.experts.resolve())
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if not args.validate_only:
        for expert in experts:
            run_inference(
                expert,
                output / f"expert_{expert['id']}_{expert['name']}",
                args.manifest.resolve(),
                args.case_limit,
                args.device,
            )
    result = validate(experts, output)
    (output / "validation.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    update_week04(output)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
