#!/usr/bin/env python3
"""Train one in-process Stage 1 segmentation baseline."""

from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import torch
import yaml

from segagent.data.dataset import CanonicalCase, load_manifest
from segagent.models.registry import (
    PROJECT_ROOT,
    create_adapter,
    get_baseline,
    load_baselines,
    with_attention,
)
from segagent.training.recipe import (
    apply_learning_rate,
    build_optimizer,
    learning_rate_scale,
    segmentation_loss,
)
from segagent.training.smoke import centered_slices, minimum_symmetric_padding

DEFAULT_TRAINING_CONFIG = PROJECT_ROOT / "configs/experiments/stage1/baseline_training.yaml"
PROCESSED_MANIFEST = PROJECT_ROOT / "data/processed/metadata/cases.json"
TRAINING_CACHE_MANIFEST = PROJECT_ROOT / "data/training_cache/metadata/cases.json"
DEFAULT_MANIFEST = (
    TRAINING_CACHE_MANIFEST if TRAINING_CACHE_MANIFEST.exists() else PROCESSED_MANIFEST
)
DEFAULT_BUILD_SUMMARY = PROJECT_ROOT / "data/canonical/metadata/build_summary.json"


def resolve_training(shared: dict[str, Any], model_config: dict[str, Any]) -> dict[str, Any]:
    """Overlay the model recipe on the shared Stage 1 training defaults."""
    settings = dict(shared)
    override = model_config.get("training") or {}
    if not isinstance(override, dict):
        raise TypeError("model.training must be a mapping")
    settings.update(override)
    for key in ("loss", "augmentation", "validation"):
        if isinstance(override.get(key), dict):
            merged = dict(shared.get(key, {}))
            merged.update(override[key])
            settings[key] = merged
    if "batch_size" not in settings:
        settings["batch_size"] = int(model_config.get("batch_size", 1))
    return settings


def read_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"Expected a YAML mapping in {path}")
    return payload


def git_commit() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=False
    )
    return result.stdout.strip() or None


def choose_center(label: np.ndarray, rng: random.Random, positive_probability: float) -> tuple[int, ...]:
    positive = np.argwhere(label > 0)
    if positive.size and rng.random() < positive_probability:
        return tuple(int(value) for value in positive[rng.randrange(len(positive))])
    return tuple(rng.randrange(length) for length in label.shape)


def extract_patch(
    image_proxy: Any,
    label_volume: np.ndarray,
    center: tuple[int, ...],
    patch_size: tuple[int, ...],
    spatial_dims: int,
    rng: random.Random,
    augment: bool,
    flip_probability: float,
    image_slices: dict[int, np.ndarray] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if spatial_dims == 3:
        slices = centered_slices(label_volume.shape, patch_size, center)
        image = np.asarray(image_proxy[slices], dtype=np.float32)
        label = np.asarray(label_volume[slices])
    elif spatial_dims == 2:
        z_index = center[2]
        if image_slices is not None and z_index in image_slices:
            image_slice = image_slices[z_index]
        else:
            image_slice = np.asarray(image_proxy[:, :, z_index], dtype=np.float32)
            if image_slices is not None:
                image_slices[z_index] = image_slice
        label_slice = np.asarray(label_volume[:, :, z_index])
        padding = minimum_symmetric_padding(label_slice.shape, patch_size)
        if any(before or after for before, after in padding):
            image_slice = np.pad(image_slice, padding, mode="constant", constant_values=0.0)
            label_slice = np.pad(label_slice, padding, mode="constant", constant_values=0)
        padded_center = tuple(
            midpoint + before for midpoint, (before, _) in zip(center[:2], padding, strict=True)
        )
        xy_slices = centered_slices(label_slice.shape, patch_size, padded_center)
        image = image_slice[xy_slices]
        label = label_slice[xy_slices]
    else:
        raise ValueError(f"Unsupported spatial_dims={spatial_dims}")

    image_tensor = torch.from_numpy(np.ascontiguousarray(image))[None]
    label_tensor = torch.from_numpy(np.ascontiguousarray(label)).long()
    if augment:
        for axis in range(spatial_dims):
            if rng.random() < flip_probability:
                image_tensor = torch.flip(image_tensor, dims=(axis + 1,))
                label_tensor = torch.flip(label_tensor, dims=(axis,))
    return image_tensor, label_tensor


def load_patch(
    case: CanonicalCase,
    patch_size: tuple[int, ...],
    spatial_dims: int,
    rng: random.Random,
    positive_probability: float,
    augment: bool,
    flip_probability: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    label_volume = np.asarray(nib.load(str(case.label)).dataobj)
    center = choose_center(label_volume, rng, positive_probability)
    image_proxy = nib.load(str(case.image)).dataobj
    return extract_patch(
        image_proxy,
        label_volume,
        center,
        patch_size,
        spatial_dims,
        rng,
        augment,
        flip_probability,
    )


def load_batch(
    cases: list[CanonicalCase],
    patch_size: tuple[int, ...],
    spatial_dims: int,
    batch_size: int,
    rng: random.Random,
    positive_probability: float,
    flip_probability: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Read one case and cut a whole batch of patches from it."""
    case = cases[rng.randrange(len(cases))]
    label_volume = np.asarray(nib.load(str(case.label)).dataobj)
    image_proxy = nib.load(str(case.image)).dataobj
    positive = np.argwhere(label_volume > 0)
    image_slices: dict[int, np.ndarray] = {}
    images = []
    targets = []
    for _ in range(batch_size):
        if positive.size and rng.random() < positive_probability:
            center = tuple(int(value) for value in positive[rng.randrange(len(positive))])
        else:
            center = tuple(rng.randrange(int(length)) for length in label_volume.shape)
        image, target = extract_patch(
            image_proxy,
            label_volume,
            center,
            patch_size,
            spatial_dims,
            rng,
            True,
            flip_probability,
            image_slices if spatial_dims == 2 else None,
        )
        images.append(image)
        targets.append(target)
    return torch.stack(images), torch.stack(targets)


def foreground_dice(logits: torch.Tensor, target: torch.Tensor) -> float:
    prediction = logits.argmax(dim=1) == 1
    truth = target == 1
    intersection = torch.logical_and(prediction, truth).sum().item()
    denominator = prediction.sum().item() + truth.sum().item()
    return 1.0 if denominator == 0 else 2.0 * intersection / denominator


def run_epoch(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    cases: list[CanonicalCase],
    model_config: dict[str, Any],
    settings: dict[str, Any],
    rng: random.Random,
    device: torch.device,
) -> float:
    model.train()
    losses = []
    batch_size = int(settings.get("batch_size", 1))
    accumulation = int(settings.get("gradient_accumulation", 1))
    cross_entropy_weight = float(settings["loss"]["cross_entropy_weight"])
    dice_weight = float(settings["loss"]["dice_weight"])
    patch_size = tuple(model_config["patch_size"])
    spatial_dims = int(model_config["spatial_dims"])
    positive_probability = float(settings["positive_patch_probability"])
    flip_probability = float(settings["augmentation"]["random_flip_probability"])
    steps = int(settings["steps_per_epoch"])
    skipped_steps = 0
    # One volume supplies the whole batch. The next volume is read while the GPU runs.
    with ThreadPoolExecutor(max_workers=1) as loader:
        pending = loader.submit(
            load_batch,
            cases,
            patch_size,
            spatial_dims,
            batch_size,
            rng,
            positive_probability,
            flip_probability,
        )
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            nonfinite = False
            for micro in range(accumulation):
                image_batch, target_batch = pending.result()
                if micro + 1 < accumulation or _ + 1 < steps:
                    pending = loader.submit(
                        load_batch,
                        cases,
                        patch_size,
                        spatial_dims,
                        batch_size,
                        rng,
                        positive_probability,
                        flip_probability,
                    )
                image_batch = image_batch.to(device, non_blocking=True)
                target_batch = target_batch.to(device, non_blocking=True)
                with torch.autocast(
                    device_type=device.type,
                    enabled=device.type == "cuda",
                    dtype=torch.bfloat16,
                ):
                    logits = model(image_batch)
                loss = segmentation_loss(
                    logits, target_batch, cross_entropy_weight, dice_weight
                ) / accumulation
                if not torch.isfinite(loss):
                    nonfinite = True
                    break
                scaler.scale(loss).backward()
                step_loss += float(loss.detach().cpu())
            if nonfinite:
                optimizer.zero_grad(set_to_none=True)
                skipped_steps += 1
                continue
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(settings.get("max_gradient_norm", 1.0))
            )
            scaler.step(optimizer)
            scaler.update()
            if not torch.isfinite(grad_norm):
                skipped_steps += 1
                continue
            losses.append(step_loss)
    if not losses:
        raise FloatingPointError(f"Non-finite training loss on all {steps} steps")
    if skipped_steps:
        print(
            json.dumps({"skipped_nonfinite_steps": skipped_steps, "kept_steps": len(losses)}),
            flush=True,
        )
    return float(np.mean(losses))


@torch.no_grad()
def validate(
    model: torch.nn.Module,
    cases: list[CanonicalCase],
    model_config: dict[str, Any],
    settings: dict[str, Any],
    seed: int,
    device: torch.device,
) -> float:
    model.eval()
    rng = random.Random(seed)
    scores = []
    limit = min(len(cases), int(settings["validation"]["cases_per_epoch"]))
    for case in cases[:limit]:
        image, target = load_patch(
            case,
            tuple(model_config["patch_size"]),
            int(model_config["spatial_dims"]),
            rng,
            1.0,
            False,
            0.0,
        )
        logits = model(image[None].to(device))
        if isinstance(logits, (list, tuple)):
            logits = logits[0]
        scores.append(foreground_dice(logits, target[None].to(device)))
    return float(np.mean(scores))


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_dice: float,
    scaler: torch.amp.GradScaler | None = None,
) -> None:
    payload = {
        "epoch": epoch,
        "best_val_dice": best_dice,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }
    if scaler is not None:
        payload["scaler_state_dict"] = scaler.state_dict()
    torch.save(payload, path)


def _move_optimizer_state(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--config", type=Path, default=DEFAULT_TRAINING_CONFIG)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--run-id")
    parser.add_argument("--seed", type=int, help="Override the configured random seed")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--steps-per-epoch", type=int)
    parser.add_argument("--allow-incomplete-data", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--attention-config", type=Path)
    parser.add_argument("--experiment-stage", choices=("stage1", "stage2"), default="stage1")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue an existing run from checkpoints/.../last.pt",
    )
    args = parser.parse_args()

    spec = get_baseline(args.model, load_baselines())
    if args.attention_config:
        if spec.name != "segformer":
            raise ValueError("Stage 2 attention is currently implemented for SegFormer only")
        spec = with_attention(spec, args.attention_config)
    adapter = create_adapter(spec)
    if adapter.external_pipeline:
        raise ValueError("nnU-Net uses its external training pipeline")
    settings = resolve_training(read_yaml(args.config.resolve())["training"], spec.model)
    if args.seed is not None:
        settings["seed"] = args.seed
    if args.epochs is not None:
        settings["epochs"] = args.epochs
    if args.steps_per_epoch is not None:
        settings["steps_per_epoch"] = args.steps_per_epoch

    cases = load_manifest(args.manifest.resolve())
    expected = 888
    if DEFAULT_BUILD_SUMMARY.exists():
        build_summary = json.loads(DEFAULT_BUILD_SUMMARY.read_text(encoding="utf-8"))
        expected = int(build_summary["built_cases"])
    if len(cases) < expected and not args.allow_incomplete_data:
        raise RuntimeError(
            f"Refusing formal training with {len(cases)}/{expected} processed cases; "
            "pass --allow-incomplete-data only for development runs"
        )
    train_cases = sorted((case for case in cases if case.split == "train"), key=lambda case: case.case_id)
    validation_cases = sorted(
        (case for case in cases if case.split == "validation"), key=lambda case: case.case_id
    )
    if not train_cases or not validation_cases:
        raise RuntimeError("Training and validation cases are both required")

    device_name = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    device = torch.device(device_name)
    seed = int(settings["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = random.Random(seed)

    attention_name = spec.model.get("attention", {}).get("name")
    artifact_name = f"{spec.name}_{attention_name}" if attention_name else spec.name
    run_id = args.run_id or datetime.now().strftime(f"%Y%m%d-%H%M%S-{artifact_name}-seed{seed}")
    experiment_dir = PROJECT_ROOT / "experiments" / args.experiment_stage / artifact_name / run_id
    checkpoint_dir = PROJECT_ROOT / "checkpoints" / args.experiment_stage / artifact_name / run_id
    metrics_path = experiment_dir / "metrics/history.jsonl"
    run_path = experiment_dir / "run.json"
    resume_epoch = 0
    prior_elapsed = 0.0
    resume_checkpoint: dict[str, Any] | None = None
    if args.resume:
        if args.run_id is None:
            raise ValueError("--resume requires --run-id")
        checkpoint_path = checkpoint_dir / "last.pt"
        if not run_path.is_file() or not checkpoint_path.is_file() or not metrics_path.is_file():
            raise FileNotFoundError(f"Cannot resume {artifact_name}/{run_id}")
        history_lines = [line for line in metrics_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        history = [json.loads(line) for line in history_lines]
        if not history:
            raise RuntimeError(f"Cannot resume {run_id}: metrics history is empty")
        resume_checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        resume_epoch = int(resume_checkpoint["epoch"])
        history_epoch = int(history[-1]["epoch"])
        if history_epoch == resume_epoch + 1:
            history_lines = history_lines[:-1]
            metrics_path.write_text("".join(f"{line}\n" for line in history_lines), encoding="utf-8")
            history = history[:-1]
        elif history_epoch != resume_epoch:
            raise RuntimeError(
                f"Checkpoint epoch {resume_epoch} does not match history epoch {history_epoch}"
            )
        prior_elapsed = float(history[-1]["elapsed_seconds"]) if history else 0.0
        metadata = json.loads(run_path.read_text(encoding="utf-8"))
        metadata["status"] = "running"
        metadata["resumed_at"] = datetime.now(UTC).isoformat()
        metadata["resumed_from_epoch"] = resume_epoch
        rng.seed(seed + resume_epoch)
        np.random.seed(seed + resume_epoch)
        torch.manual_seed(seed + resume_epoch)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed + resume_epoch)
    else:
        if experiment_dir.exists() or checkpoint_dir.exists():
            raise FileExistsError(f"Run already exists: {spec.name}/{run_id}")
        (experiment_dir / "logs").mkdir(parents=True)
        (experiment_dir / "metrics").mkdir()
        checkpoint_dir.mkdir(parents=True)
        shutil.copy2(spec.config_path, experiment_dir / "model.yaml")
        shutil.copy2(args.config, experiment_dir / "training_source.yaml")
        (experiment_dir / "training.yaml").write_text(
            yaml.safe_dump({"training": settings}, sort_keys=False),
            encoding="utf-8",
        )
        if args.attention_config:
            shutil.copy2(args.attention_config, experiment_dir / "attention.yaml")
        metadata = {
            "run_id": run_id,
            "model": spec.name,
            "artifact_name": artifact_name,
            "stage": args.experiment_stage,
            "attention": spec.model.get("attention"),
            "status": "running",
            "started_at": datetime.now(UTC).isoformat(),
            "git_commit": git_commit(),
            "seed": seed,
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "dataset_cases": len(cases),
            "dataset_manifest": str(args.manifest.resolve()),
            "train_cases": len(train_cases),
            "validation_cases": len(validation_cases),
            "formal_dataset_complete": len(cases) >= expected,
        }
    run_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    model = adapter.build().to(device)
    base_learning_rate = float(settings["learning_rate"])
    optimizer = build_optimizer(
        str(settings.get("optimizer", "AdamW")),
        model.parameters(),
        base_learning_rate,
        float(settings["weight_decay"]),
        momentum=float(settings.get("momentum", 0.99)),
    )
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    best_dice = -1.0
    if resume_checkpoint is not None:
        model.load_state_dict(resume_checkpoint["model_state_dict"])
        optimizer.load_state_dict(resume_checkpoint["optimizer_state_dict"])
        _move_optimizer_state(optimizer, device)
        if "scaler_state_dict" in resume_checkpoint:
            scaler.load_state_dict(resume_checkpoint["scaler_state_dict"])
        best_dice = float(resume_checkpoint["best_val_dice"])
    started = time.perf_counter()
    total_epochs = int(settings["epochs"])
    print(
        json.dumps(
            {
                "status": "training",
                "model": spec.name,
                "epochs": total_epochs,
                "resume_epoch": resume_epoch,
                "steps_per_epoch": int(settings["steps_per_epoch"]),
                "batch_size": int(settings.get("batch_size", 1)),
                "gradient_accumulation": int(settings.get("gradient_accumulation", 1)),
                "optimizer": settings.get("optimizer", "AdamW"),
                "lr_schedule": settings.get("lr_schedule", "constant"),
            }
        ),
        flush=True,
    )
    try:
        with metrics_path.open("a", encoding="utf-8") as metrics_file:
            for epoch in range(resume_epoch + 1, total_epochs + 1):
                learning_rate = base_learning_rate * learning_rate_scale(
                    epoch,
                    total_epochs,
                    str(settings.get("lr_schedule", "constant")),
                    power=float(settings.get("poly_power", 0.9)),
                    warmup_epochs=int(settings.get("warmup_epochs", 0)),
                )
                apply_learning_rate(optimizer, learning_rate)
                train_loss = run_epoch(
                    model, optimizer, scaler, train_cases, spec.model, settings, rng, device
                )
                val_dice = validate(
                    model, validation_cases, spec.model, settings, seed + epoch, device
                )
                row = {
                    "epoch": epoch,
                    "learning_rate": learning_rate,
                    "train_loss": train_loss,
                    "val_dice": val_dice,
                    "elapsed_seconds": round(prior_elapsed + time.perf_counter() - started, 3),
                }
                metrics_file.write(json.dumps(row) + "\n")
                metrics_file.flush()
                print(json.dumps(row), flush=True)
                if val_dice > best_dice:
                    best_dice = val_dice
                    save_checkpoint(
                        checkpoint_dir / "best.pt", model, optimizer, epoch, best_dice, scaler
                    )
                save_checkpoint(checkpoint_dir / "last.pt", model, optimizer, epoch, best_dice, scaler)
    except BaseException:
        metadata["status"] = "failed"
        metadata["finished_at"] = datetime.now(UTC).isoformat()
        run_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        raise

    metadata.update(
        {
            "status": "completed",
            "finished_at": datetime.now(UTC).isoformat(),
            "best_val_dice": best_dice,
        }
    )
    run_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
