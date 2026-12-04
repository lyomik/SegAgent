#!/usr/bin/env python3
"""Train nnU-Net v2, then PVTFormer (PVT v2 B3), on one GPU.

nnU-Net uses the official 1000-epoch trainer. The earlier 100-epoch run is
left in place. PVTFormer uses the recipe in configs/models/pvtformer.yaml.

The 2026-11-16 run died at epoch 51 with a sticky CUDA_ERROR_UNKNOWN while
pinning host memory (exit -6, SIGABRT). The same GPU then finished PVTFormer,
so the context can be recreated. This runner keeps the official batch size,
caps augmentation workers, checkpoints every 5 epochs, and resumes after a
CUDA abort instead of abandoning the run.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from segagent.models.registry import PROJECT_ROOT

QUEUE_ID = "20261116-nnunet-pvtformer-v1"
PVT_RUN_ID = "20261116-pvtformer-recipe-seed42"
DATASET_ID = "501"
QUEUE_DIR = PROJECT_ROOT / "experiments/stage1/training_queue" / QUEUE_ID
NNUNET_RAW = PROJECT_ROOT / "data/nnunet/raw"
NNUNET_PREPROCESSED = PROJECT_ROOT / "data/nnunet/preprocessed"
NNUNET_RESULTS = PROJECT_ROOT / "checkpoints/stage1/nnunet"
NNUNET_FOLD = (
    NNUNET_RESULTS
    / "Dataset501_LIDC_IDRI"
    / "nnUNetTrainer__nnUNetPlans__3d_fullres"
    / "fold_0"
)
PVT_RUN_JSON = PROJECT_ROOT / "experiments/stage1/pvtformer" / PVT_RUN_ID / "run.json"
NNUNET_ATTEMPTS = 30
NNUNET_RETRY_SECONDS = 60
NNUNET_SAVE_EVERY = 5
NNUNET_WORKERS = 4


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def save_state(state: dict[str, Any]) -> None:
    path = QUEUE_DIR / "track.json"
    path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")


def log(message: str) -> None:
    line = f"{now()} {message}"
    print(line, flush=True)
    with (QUEUE_DIR / "logs" / "orchestrator.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def run_logged(command: list[str], log_path: Path, env: dict[str, str]) -> int:
    log("RUN " + " ".join(command))
    with log_path.open("w", encoding="utf-8") as handle:
        process = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    log(f"EXIT {process.returncode} {log_path.name}")
    return process.returncode


def nnunet_env(python: str) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "nnUNet_raw": str(NNUNET_RAW),
            "nnUNet_preprocessed": str(NNUNET_PREPROCESSED),
            "nnUNet_results": str(NNUNET_RESULTS),
            "nnUNet_compile": "false",
            "nnUNet_n_proc_DA": str(NNUNET_WORKERS),
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "PYTHONUNBUFFERED": "1",
            "PATH": "/usr/lib/wsl/lib"
            + os.pathsep
            + str(Path(python).parent)
            + os.pathsep
            + env.get("PATH", ""),
        }
    )
    return env


def nnunet_finished() -> bool:
    return (NNUNET_FOLD / "checkpoint_final.pth").is_file()


def pvtformer_finished() -> bool:
    if not PVT_RUN_JSON.is_file():
        return False
    payload = json.loads(PVT_RUN_JSON.read_text(encoding="utf-8"))
    return payload.get("status") == "completed"


def nvidia_smi_bin() -> str | None:
    for candidate in (
        shutil.which("nvidia-smi"),
        "/usr/lib/wsl/lib/nvidia-smi",
        "/usr/bin/nvidia-smi",
    ):
        if candidate and Path(candidate).is_file():
            return candidate
    return None


def gpu_visible() -> bool:
    binary = nvidia_smi_bin()
    if binary is None:
        return False
    try:
        result = subprocess.run(
            [binary, "-L"],
            check=False,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        return False
    return result.returncode == 0 and "GPU" in result.stdout


def wait_for_gpu() -> None:
    for probe in range(1, 6):
        if gpu_visible():
            return
        log(f"GPU not visible (probe {probe}/5); waiting {NNUNET_RETRY_SECONDS}s")
        time.sleep(NNUNET_RETRY_SECONDS)
    log("GPU still not visible; the next attempt will start anyway")


def run_nnunet_worker(argv: list[str]) -> int:
    """Official nnU-Net trainer in its own process, with a shorter save interval.

    A CUDA abort kills this process. The parent keeps running and starts again
    from checkpoint_latest.pth.
    """
    import torch
    from torch.backends import cudnn

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    if not torch.cuda.is_available():
        print("CUDA is not available", flush=True)
        return 1

    parser = argparse.ArgumentParser()
    parser.add_argument("--c", action="store_true")
    args = parser.parse_args(argv)

    from nnunetv2.run.run_training import get_trainer_from_args, maybe_load_checkpoint

    device = torch.device("cuda")
    trainer = get_trainer_from_args(
        DATASET_ID,
        "3d_fullres",
        0,
        "nnUNetTrainer",
        "nnUNetPlans",
        args.c,
        device=device,
    )
    trainer.save_every = NNUNET_SAVE_EVERY
    maybe_load_checkpoint(trainer, args.c, False, None)
    print(
        "SegAgent nnU-Net worker: "
        f"continue={args.c} current_epoch={trainer.current_epoch} "
        f"save_every={trainer.save_every} "
        f"nnUNet_n_proc_DA={os.environ.get('nnUNet_n_proc_DA')} "
        f"PYTORCH_CUDA_ALLOC_CONF={os.environ.get('PYTORCH_CUDA_ALLOC_CONF')}",
        flush=True,
    )
    cudnn.deterministic = False
    cudnn.benchmark = True
    trainer.run_training()
    trainer.perform_actual_validation(False)
    return 0


def train_nnunet(python: str, state: dict[str, Any]) -> int:
    step = state["steps"]["nnunet_train"]
    if nnunet_finished():
        step.update({"status": "completed", "updated_at": datetime.now(UTC).isoformat()})
        save_state(state)
        log("nnU-Net checkpoint_final.pth already present; skipping")
        return 0
    source_split = NNUNET_RAW / "Dataset501_LIDC_IDRI/splits_final.json"
    target_split = NNUNET_PREPROCESSED / "Dataset501_LIDC_IDRI/splits_final.json"
    target_split.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_split, target_split)
    state["current_step"] = "nnunet_train"
    last_code = 1
    for attempt in range(1, NNUNET_ATTEMPTS + 1):
        command = [python, str(PROJECT_ROOT / "scripts/run_nnunet_pvtformer.py"), "--worker"]
        latest = NNUNET_FOLD / "checkpoint_latest.pth"
        final = NNUNET_FOLD / "checkpoint_final.pth"
        resume_from = latest if latest.is_file() else final
        if resume_from.is_file():
            command.append("--c")
            log(f"resuming nnU-Net from {resume_from.name}")
        else:
            log("starting nnU-Net from scratch")
        step.update(
            {
                "status": "running",
                "attempt": attempt,
                "save_every": NNUNET_SAVE_EVERY,
                "data_augmentation_processes": NNUNET_WORKERS,
                "updated_at": datetime.now(UTC).isoformat(),
            }
        )
        save_state(state)
        wait_for_gpu()
        log_path = QUEUE_DIR / "logs" / f"nnunet-train-{attempt:02d}.log"
        last_code = run_logged(command, log_path, nnunet_env(python))
        if last_code == 0 and nnunet_finished():
            break
        log(f"nnU-Net attempt {attempt}/{NNUNET_ATTEMPTS} failed with status {last_code}")
        if attempt == NNUNET_ATTEMPTS or nnunet_finished():
            break
        log(f"waiting {NNUNET_RETRY_SECONDS}s before resuming from the last checkpoint")
        time.sleep(NNUNET_RETRY_SECONDS)
    finished = last_code == 0 and nnunet_finished()
    step.update(
        {
            "status": "completed" if finished else "failed",
            "return_code": last_code,
            "updated_at": datetime.now(UTC).isoformat(),
        }
    )
    save_state(state)
    return 0 if finished else last_code or 1


def train_pvtformer(python: str, state: dict[str, Any]) -> int:
    step = state["steps"]["pvtformer_train"]
    if pvtformer_finished():
        step.update({"status": "completed", "updated_at": datetime.now(UTC).isoformat()})
        save_state(state)
        log(f"PVTFormer {PVT_RUN_ID} already completed; skipping")
        return 0
    command = [
        python,
        "scripts/train.py",
        "pvtformer",
        "--run-id",
        PVT_RUN_ID,
        "--device",
        "cuda",
    ]
    last_checkpoint = PROJECT_ROOT / "checkpoints/stage1/pvtformer" / PVT_RUN_ID / "last.pt"
    if last_checkpoint.is_file():
        command.append("--resume")
        log(f"resuming PVTFormer {PVT_RUN_ID}")
    step.update({"status": "running", "updated_at": datetime.now(UTC).isoformat(), "run_id": PVT_RUN_ID})
    state["current_step"] = "pvtformer_train"
    save_state(state)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    return_code = run_logged(command, QUEUE_DIR / "logs" / "pvtformer-train.log", env)
    finished = return_code == 0 and pvtformer_finished()
    step.update(
        {
            "status": "completed" if finished else "failed",
            "return_code": return_code,
            "updated_at": datetime.now(UTC).isoformat(),
        }
    )
    save_state(state)
    return 0 if finished else return_code or 1


def main() -> int:
    QUEUE_DIR.joinpath("logs").mkdir(parents=True, exist_ok=True)
    state_path = QUEUE_DIR / "track.json"
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
    else:
        state = {
            "queue_id": QUEUE_ID,
            "status": "running",
            "started_at": datetime.now(UTC).isoformat(),
            "order": ["nnunet_train", "pvtformer_train"],
            "steps": {
                "nnunet_train": {"status": "queued"},
                "pvtformer_train": {"status": "queued"},
            },
        }
    state["status"] = "running"
    state["updated_at"] = datetime.now(UTC).isoformat()
    save_state(state)
    (QUEUE_DIR / "orchestrator.pid").write_text(str(os.getpid()) + "\n", encoding="utf-8")
    python = str(PROJECT_ROOT / ".venv/bin/python")
    log(f"queue started pid {os.getpid()}")
    nnunet_status = train_nnunet(python, state)
    if nnunet_status != 0:
        log(f"nnU-Net failed with status {nnunet_status}; PVTFormer will still start")
    pvt_status = train_pvtformer(python, state)
    state["status"] = "completed" if nnunet_status == 0 and pvt_status == 0 else "completed_with_failures"
    state["finished_at"] = datetime.now(UTC).isoformat()
    state["updated_at"] = state["finished_at"]
    save_state(state)
    log(f"queue finished status {state['status']}")
    return 0 if state["status"] == "completed" else 1


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        raise SystemExit(run_nnunet_worker(sys.argv[2:]))
    raise SystemExit(main())
