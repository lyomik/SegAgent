#!/usr/bin/env python3
"""Score validation nodules with the nodule-centered 64³ protocol.

The protocol is the one in docs/Stage1/Evaluation.md: one 64³ crop per
validation nodule, centered on the instance centroid. 3D models receive the
crop; 2D models receive each axial slice as 64×64. Dice, HD95 and ASD are
computed per nodule and then averaged. An empty prediction makes the surface
distances infinite; those nodules stay in the Dice mean and are counted
separately for the surface means.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from segagent.data.dataset import CanonicalCase, load_manifest
from segagent.evaluation.metrics import asd, binary_segmentation_metrics
from segagent.models.registry import PROJECT_ROOT, create_adapter, get_baseline, load_baselines


CUBE = 64
SPACING = (1.0, 1.0, 1.0)
MANIFEST = PROJECT_ROOT / "data/processed/metadata/cases.json"
NNUNET_ROOT = (
    PROJECT_ROOT
    / "checkpoints/stage1/nnunet/Dataset501_LIDC_IDRI/nnUNetTrainer__nnUNetPlans__3d_fullres"
)
CHECKPOINTS = {
    "nnunet": NNUNET_ROOT / "fold_0/checkpoint_final.pth",
    "segresnet": PROJECT_ROOT / "checkpoints/stage1/segresnet/20261123-segresnet-recipe-seed42/best.pt",
    "segformer": PROJECT_ROOT / "checkpoints/stage1/segformer/20261111-segformer-recipe-seed42/best.pt",
    "swin_unetr": PROJECT_ROOT / "checkpoints/stage1/swin_unetr/20261119-swin_unetr-recipe-seed42/best.pt",
    "pvtformer": PROJECT_ROOT / "checkpoints/stage1/pvtformer/20261116-pvtformer-recipe-seed42/best.pt",
}
DISPLAY = {
    "nnunet": "nnU-Net v2",
    "segresnet": "SegResNet",
    "segformer": "SegFormer",
    "swin_unetr": "Swin-UNETR",
    "pvtformer": "PVTFormer",
}
GRADES = (
    (0.873, 2.95, 1.03, "同協議 SOTA"),
    (0.849, 3.62, 1.28, "公開強基準"),
    (0.824, 4.21, 1.42, "合格"),
)


@dataclass(frozen=True)
class NoduleCrop:
    case_id: str
    nodule_id: int
    center_xyz: tuple[int, int, int]
    image: np.ndarray
    target: np.ndarray


def crop_centered(volume: np.ndarray, center: tuple[int, ...], size: int = CUBE) -> np.ndarray:
    """Return a cube centered on ``center``, padding out-of-volume voxels with 0."""
    if volume.ndim != len(center):
        raise ValueError("center rank must match the volume")
    half = size // 2
    output = np.zeros((size,) * volume.ndim, dtype=volume.dtype)
    source_slices = []
    destination_slices = []
    for axis, midpoint in enumerate(center):
        start = int(midpoint) - half
        stop = start + size
        source_start = max(0, start)
        source_stop = min(volume.shape[axis], stop)
        destination_start = source_start - start
        destination_stop = destination_start + (source_stop - source_start)
        source_slices.append(slice(source_start, source_stop))
        destination_slices.append(slice(destination_start, destination_stop))
    output[tuple(destination_slices)] = volume[tuple(source_slices)]
    return output


def collect_nodules(cases: list[CanonicalCase]) -> list[NoduleCrop]:
    nodules: list[NoduleCrop] = []
    for index, case in enumerate(cases, start=1):
        image = np.asarray(nib.load(str(case.image)).dataobj, dtype=np.float32)
        label = np.asarray(nib.load(str(case.label)).dataobj)
        instances = np.asarray(nib.load(str(case.instances)).dataobj)
        if image.shape != label.shape or image.shape != instances.shape:
            raise ValueError(f"{case.case_id} image, label and instances differ in shape")
        for nodule_id in np.unique(instances):
            if int(nodule_id) == 0:
                continue
            coordinates = np.argwhere(instances == nodule_id)
            center = tuple(int(round(float(value))) for value in coordinates.mean(axis=0))
            target = crop_centered(label, center) > 0
            if not target.any():
                raise ValueError(f"{case.case_id} nodule {int(nodule_id)} left an empty 64³ label")
            nodules.append(
                NoduleCrop(
                    case_id=case.case_id,
                    nodule_id=int(nodule_id),
                    center_xyz=(center[0], center[1], center[2]),
                    image=crop_centered(image, center),
                    target=target,
                )
            )
        print(
            json.dumps({"stage": "index", "progress": f"{index}/{len(cases)}", "nodules": len(nodules)}),
            flush=True,
        )
    return nodules


def _logits(output: object) -> torch.Tensor:
    return output[0] if isinstance(output, (list, tuple)) else output  # type: ignore[index]


def ct_normalize(image: np.ndarray, plans: dict) -> np.ndarray:
    """Apply the dataset CTNormalization stored in the nnU-Net plans."""
    stats = plans["foreground_intensity_properties_per_channel"]["0"]
    clipped = np.clip(image, stats["percentile_00_5"], stats["percentile_99_5"])
    return ((clipped - stats["mean"]) / max(float(stats["std"]), 1e-8)).astype(np.float32)


def load_nnunet(checkpoint_path: Path, device: torch.device) -> torch.nn.Module:
    from nnunetv2.utilities.get_network_from_plans import get_network_from_plans

    plans = json.loads((NNUNET_ROOT / "plans.json").read_text(encoding="utf-8"))
    architecture = plans["configurations"]["3d_fullres"]["architecture"]
    network = get_network_from_plans(
        architecture["network_class_name"],
        architecture["arch_kwargs"],
        architecture["_kw_requires_import"],
        1,
        2,
        allow_init=False,
        deep_supervision=False,
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    network.load_state_dict(checkpoint["network_weights"], strict=True)
    return network.eval().to(device)


def load_inprocess(model_name: str, checkpoint_path: Path, device: torch.device) -> torch.nn.Module:
    spec = get_baseline(model_name, load_baselines())
    model = create_adapter(spec).build()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.eval().to(device)


@torch.inference_mode()
def predict_cube(
    model: torch.nn.Module,
    image: np.ndarray,
    spatial_dims: int,
    device: torch.device,
) -> np.ndarray:
    if spatial_dims == 3:
        tensor = torch.from_numpy(image.copy())[None, None].to(device)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = _logits(model(tensor))
        return logits.argmax(dim=1)[0].byte().cpu().numpy()

    # Axial slices of the cube. NIfTI arrays are (x, y, z).
    batch = np.moveaxis(image, 2, 0)
    tensor = torch.from_numpy(batch.copy())[:, None].to(device)
    with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
        logits = _logits(model(tensor))
    labels = logits.argmax(dim=1).byte().cpu().numpy()
    if labels.shape[-2:] != (CUBE, CUBE):
        raise RuntimeError(f"2D prediction shape {labels.shape} is not {CUBE}×{CUBE}")
    return np.moveaxis(labels, 0, 2)


def summarize(rows: list[dict]) -> dict:
    dice = np.asarray([row["dice"] for row in rows], dtype=np.float64)
    finite_hd = np.asarray(
        [row["hd95_mm"] for row in rows if np.isfinite(row["hd95_mm"])], dtype=np.float64
    )
    finite_asd = np.asarray(
        [row["asd_mm"] for row in rows if np.isfinite(row["asd_mm"])], dtype=np.float64
    )
    infinite = int(sum(not np.isfinite(row["hd95_mm"]) for row in rows))

    def mean_std(values: np.ndarray) -> tuple[float | None, float | None]:
        if values.size == 0:
            return None, None
        std = float(values.std(ddof=1)) if values.size > 1 else 0.0
        return float(values.mean()), std

    dice_mean, dice_std = mean_std(dice)
    hd_mean, hd_std = mean_std(finite_hd)
    asd_mean, asd_std = mean_std(finite_asd)
    grade = "未達合格"
    if infinite == 0 and dice_mean is not None and hd_mean is not None and asd_mean is not None:
        for dice_bar, hd_bar, asd_bar, name in GRADES:
            if dice_mean >= dice_bar and hd_mean <= hd_bar and asd_mean <= asd_bar:
                grade = name
                break
    return {
        "nodule_count": len(rows),
        "dice_mean": dice_mean,
        "dice_std": dice_std,
        "hd95_mm_mean": hd_mean,
        "hd95_mm_std": hd_std,
        "asd_mm_mean": asd_mean,
        "asd_mm_std": asd_std,
        "surface_infinite_count": infinite,
        "grade": grade,
    }


def score_model(
    model_name: str,
    nodules: list[NoduleCrop],
    device: torch.device,
    output_dir: Path,
) -> dict:
    checkpoint = CHECKPOINTS[model_name]
    if model_name == "nnunet":
        plans = json.loads((NNUNET_ROOT / "plans.json").read_text(encoding="utf-8"))
        model = load_nnunet(checkpoint, device)
        spatial_dims = 3
        images = [ct_normalize(nodule.image, plans) for nodule in nodules]
    else:
        spec = get_baseline(model_name, load_baselines())
        spatial_dims = int(spec.model["spatial_dims"])
        model = load_inprocess(model_name, checkpoint, device)
        images = [nodule.image for nodule in nodules]

    rows = []
    for index, (nodule, image) in enumerate(zip(nodules, images, strict=True), start=1):
        prediction = predict_cube(model, image, spatial_dims, device) > 0
        metrics = binary_segmentation_metrics(prediction, nodule.target, spacing=SPACING)
        rows.append(
            {
                "case_id": nodule.case_id,
                "nodule_id": nodule.nodule_id,
                "center_x": nodule.center_xyz[0],
                "center_y": nodule.center_xyz[1],
                "center_z": nodule.center_xyz[2],
                "dice": metrics.dice,
                "hd95_mm": metrics.hd95_mm,
                "asd_mm": asd(prediction, nodule.target, spacing=SPACING),
            }
        )
        if index % 25 == 0 or index == len(nodules):
            print(json.dumps({"model": model_name, "progress": f"{index}/{len(nodules)}"}), flush=True)

    summary = summarize(rows)
    summary.update(
        {
            "model": model_name,
            "display_name": DISPLAY[model_name],
            "checkpoint": str(checkpoint.relative_to(PROJECT_ROOT)),
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
    )
    model_dir = output_dir / model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    with (model_dir / "nodule_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (model_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=tuple(CHECKPOINTS), default=list(CHECKPOINTS))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    device_name = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device_name == "auto":
        device_name = "cpu"
    device = torch.device(device_name)
    cases = sorted(
        (case for case in load_manifest(args.manifest.resolve()) if case.split == args.split),
        key=lambda case: case.case_id,
    )
    nodules = collect_nodules(cases)
    if not nodules:
        raise RuntimeError(f"No nodules in split {args.split}")

    args.output.mkdir(parents=True, exist_ok=True)
    summaries = [score_model(name, nodules, device, args.output) for name in args.models]
    (args.output / "protocol_summary.json").write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
