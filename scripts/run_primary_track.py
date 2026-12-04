#!/usr/bin/env python3
"""Train SegFormer fully, then ensemble it with SE, ECA, and CA.

CBAM and MHSA stay deferred. Other Stage 1 architectures stay queued for a later backfill.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / ".venv/bin/python"
TRACK_ID = "20261114-segformer-primary-v1"
QUEUE = ROOT / "experiments/stage1/training_queue" / TRACK_ID
MANIFEST = ROOT / "data/training_cache/metadata/cases.json"
LABELS = ROOT / "data/training_cache/labels"
BASELINE_RUN = "20261111-segformer-recipe-seed42"
ATTENTIONS = ("se", "eca", "ca")
EXPERTS = ("baseline", "se", "eca", "ca")
DEFERRED_ATTENTIONS = ("cbam", "mhsa")
STAGE1_EVAL = ROOT / "experiments/stage1/evaluation" / TRACK_ID / "segformer"
STAGE2_EVAL = ROOT / "experiments/stage2/evaluation" / TRACK_ID
EXPERTS_ROOT = ROOT / "experiments/stage3/experts" / TRACK_ID
LEVEL1 = ROOT / "experiments/stage3/level1" / TRACK_ID
LEVEL2 = ROOT / "experiments/stage3/level2" / TRACK_ID
PROTOCOL_NOTE = (
    "所有配置均使用相同的 SegFormer MiT-B0 骨幹、資料切分、前處理、隨機種子 42、"
    "160 epochs、每 epoch 250 steps、AdamW、學習率 6e-5 的 poly 排程、CE+Dice，"
    "以及完整體積評估。注意力只重訓先前較好的 SE、ECA、CA，並與基準模型做集成。"
    "CBAM 與 MHSA 留待補測。"
)


def now() -> str:
    return datetime.now(UTC).isoformat()


def save_state(state: dict) -> None:
    path = QUEUE / "track.json"
    path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")


def log(message: str) -> None:
    print(f"{datetime.now().astimezone().isoformat(timespec='seconds')} {message}", flush=True)


def process_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def run(command: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log("RUN " + " ".join(command))
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(f"\nCOMMAND: {' '.join(command)}\n")
        handle.flush()
        subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, check=True)


def read_status(path: Path) -> str | None:
    if not path.is_file():
        return None
    return str(json.loads(path.read_text(encoding="utf-8")).get("status"))


def mark(state: dict, step: str, status: str, **extra: object) -> None:
    state["steps"].setdefault(step, {}).update({"status": status, "updated_at": now(), **extra})
    state["current_step"] = step
    state["updated_at"] = now()
    save_state(state)


def training_pids(run_id: str) -> list[int]:
    result = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, check=False)
    found = []
    for line in result.stdout.splitlines():
        if "scripts/train.py" not in line or run_id not in line:
            continue
        pid = int(line.split(None, 1)[0])
        if pid != os.getpid():
            found.append(pid)
    return found


def wait_for_existing_training(run_id: str) -> None:
    while True:
        pids = training_pids(run_id)
        if not pids:
            return
        log(f"waiting for existing training {run_id} pid {pids[0]}")
        time.sleep(60)


def train(state: dict, step: str, run_id: str, stage: str, attention: str | None) -> None:
    wait_for_existing_training(run_id)
    artifact = f"segformer_{attention}" if attention else "segformer"
    experiment = ROOT / "experiments" / stage / artifact / run_id
    checkpoint = ROOT / "checkpoints" / stage / artifact / run_id
    if read_status(experiment / "run.json") == "completed":
        mark(state, step, "completed", run_id=run_id)
        log(f"skip completed training {run_id}")
        return
    if experiment.exists() and not (checkpoint / "last.pt").is_file():
        log(f"remove unfinished run without a checkpoint: {run_id}")
        shutil.rmtree(experiment)
        if checkpoint.exists():
            shutil.rmtree(checkpoint)
    command = [
        str(PYTHON),
        "scripts/train.py",
        "segformer",
        "--run-id",
        run_id,
        "--experiment-stage",
        stage,
        "--manifest",
        str(MANIFEST),
        "--device",
        "cuda",
    ]
    if attention:
        command.extend(("--attention-config", f"configs/attention/{attention}.yaml"))
    if (checkpoint / "last.pt").is_file():
        command.append("--resume")
    mark(state, step, "running", run_id=run_id)
    run(command, QUEUE / "logs" / f"{step}.log")
    mark(state, step, "completed", run_id=run_id)


def evaluated(directory: Path) -> bool:
    inference = directory / "inference.json"
    metrics = directory / "evaluation/metrics.json"
    if not inference.is_file() or not metrics.is_file():
        return False
    payload = json.loads(inference.read_text(encoding="utf-8"))
    return int(payload.get("cases", 0)) == 133 and bool(payload.get("finished_at"))


def evaluate(state: dict, step: str, run_id: str, checkpoint: Path, output: Path, attention: str | None) -> None:
    if evaluated(output):
        mark(state, step, "completed", output=str(output.relative_to(ROOT)))
        log(f"skip completed evaluation {output.relative_to(ROOT)}")
        return
    mark(state, step, "running", output=str(output.relative_to(ROOT)))
    infer = [
        str(PYTHON),
        "scripts/inference.py",
        "--model",
        "segformer",
        "--checkpoint",
        str(checkpoint),
        "--manifest",
        str(MANIFEST),
        "--split",
        "validation",
        "--output",
        str(output),
        "--device",
        "cuda",
        "--slice-batch-size",
        "4",
    ]
    if attention:
        infer.extend(("--attention-config", f"configs/attention/{attention}.yaml"))
    run(infer, QUEUE / "logs" / f"{step}-inference.log")
    run(
        [
            str(PYTHON),
            "scripts/evaluate.py",
            "--predictions",
            str(output / "predictions"),
            "--labels",
            str(LABELS),
            "--output",
            str(output / "evaluation"),
            "--model",
            "segformer" if attention is None else f"segformer_{attention}",
            "--run-id",
            run_id,
            "--manifest",
            str(MANIFEST),
            "--split",
            "validation",
        ],
        QUEUE / "logs" / f"{step}-evaluation.log",
    )
    mark(state, step, "completed", output=str(output.relative_to(ROOT)))


def write_experts() -> None:
    experts = [
        {
            "id": 0,
            "name": "baseline",
            "model": "segformer",
            "attention_config": None,
            "checkpoint": f"checkpoints/stage1/segformer/{BASELINE_RUN}/best.pt",
            "seed": 42,
        }
    ]
    for index, name in enumerate(("se", "eca", "ca"), start=1):
        run_id = f"20261114-segformer-{name}-recipe-seed42"
        experts.append(
            {
                "id": index,
                "name": name,
                "model": "segformer",
                "attention_config": f"configs/attention/{name}.yaml",
                "checkpoint": f"checkpoints/stage2/segformer_{name}/{run_id}/best.pt",
                "seed": 42,
            }
        )
    payload = {
        "experts": experts,
        "selection": {
            "dataset": "validation",
            "status": "preset",
            "roster": list(EXPERTS),
            "rationale": (
                "Reuse the locked Stage 2 roster. Do not reselect experts from this recipe's validation scores."
            ),
        },
    }
    EXPERTS_ROOT.mkdir(parents=True, exist_ok=True)
    (EXPERTS_ROOT / "experts.yaml").write_text(
        yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )


def main() -> int:
    QUEUE.mkdir(parents=True, exist_ok=True)
    (QUEUE / "logs").mkdir(exist_ok=True)
    pid_path = QUEUE / "orchestrator.pid"
    if pid_path.is_file():
        existing = int(pid_path.read_text(encoding="utf-8").strip())
        if process_exists(existing):
            raise SystemExit(f"Primary track is already running as pid {existing}")
    pid_path.write_text(str(os.getpid()) + "\n", encoding="utf-8")

    state_path = QUEUE / "track.json"
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
    else:
        state = {
            "track_id": TRACK_ID,
            "status": "running",
            "started_at": now(),
            "model": "segformer",
            "backbone_reason": (
                "2026-10-31 full-volume Dice 0.1713 versus 0.0521 for MedNeXt; "
                "the 2026-11-11 recipe run was the only one still learning."
            ),
            "deferred_models": ["mednext", "swin_unetr", "pvtformer", "nnunet"],
            "deferred_attentions": list(DEFERRED_ATTENTIONS),
            "deferred_checks": ["attention seed 43 and 44 replications"],
            "expert_roster": list(EXPERTS),
            "steps": {},
        }
    state["status"] = "running"
    state["attentions"] = list(ATTENTIONS)
    state["deferred_attentions"] = list(DEFERRED_ATTENTIONS)
    state["expert_roster"] = list(EXPERTS)
    state["updated_at"] = now()
    save_state(state)

    try:
        train(state, "segformer_train", BASELINE_RUN, "stage1", None)
        evaluate(
            state,
            "segformer_eval",
            BASELINE_RUN,
            ROOT / f"checkpoints/stage1/segformer/{BASELINE_RUN}/best.pt",
            STAGE1_EVAL,
            None,
        )
        for attention in ATTENTIONS:
            run_id = f"20261114-segformer-{attention}-recipe-seed42"
            train(state, f"{attention}_train", run_id, "stage2", attention)
            evaluate(
                state,
                f"{attention}_eval",
                run_id,
                ROOT / f"checkpoints/stage2/segformer_{attention}/{run_id}/best.pt",
                STAGE2_EVAL / attention,
                attention,
            )
        mark(state, "stage2_summary", "running")
        run(
            [
                str(PYTHON),
                "scripts/summarize_stage2.py",
                "--root",
                str(STAGE2_EVAL),
                "--baseline",
                str(STAGE1_EVAL),
                "--skip-documents",
                "--protocol-note",
                PROTOCOL_NOTE,
            ],
            QUEUE / "logs" / "stage2-summary.log",
        )
        run(
            [
                str(PYTHON),
                "scripts/analyze_stage2_complementarity.py",
                "--root",
                str(STAGE2_EVAL),
                "--baseline",
                str(STAGE1_EVAL),
                "--output",
                str(STAGE2_EVAL / "complementarity"),
                "--names",
                *EXPERTS,
            ],
            QUEUE / "logs" / "stage2-complementarity.log",
        )
        mark(state, "stage2_summary", "completed")

        write_experts()
        validation = EXPERTS_ROOT / "validation.json"
        if not (
            validation.is_file()
            and json.loads(validation.read_text(encoding="utf-8")).get("status") == "passed"
            and int(json.loads(validation.read_text(encoding="utf-8")).get("cases", 0)) == 133
        ):
            mark(state, "stage3_experts", "running")
            run(
                [
                    str(PYTHON),
                    "scripts/prepare_stage3_experts.py",
                    "--experts",
                    str(EXPERTS_ROOT / "experts.yaml"),
                    "--manifest",
                    str(MANIFEST),
                    "--output",
                    str(EXPERTS_ROOT),
                    "--case-limit",
                    "133",
                    "--device",
                    "cuda",
                ],
                QUEUE / "logs" / "stage3-experts.log",
            )
        mark(state, "stage3_experts", "completed")

        if not (LEVEL1 / "level1_lock.json").is_file():
            mark(state, "stage3_level1", "running")
            run(
                [
                    str(PYTHON),
                    "scripts/run_stage3_level1.py",
                    "--experts-root",
                    str(EXPERTS_ROOT),
                    "--output",
                    str(LEVEL1),
                    "--baseline-eval",
                    str(STAGE1_EVAL),
                    "--attention-root",
                    str(STAGE2_EVAL),
                    "--skip-documents",
                ],
                QUEUE / "logs" / "stage3-level1.log",
            )
        mark(state, "stage3_level1", "completed")

        if not (LEVEL2 / "level2_results.md").is_file():
            mark(state, "stage3_level2", "running")
            run(
                [
                    str(PYTHON),
                    "scripts/run_stage3_level2.py",
                    "--experts-root",
                    str(EXPERTS_ROOT),
                    "--level1",
                    str(LEVEL1),
                    "--output",
                    str(LEVEL2),
                    "--skip-documents",
                ],
                QUEUE / "logs" / "stage3-level2.log",
            )
        mark(state, "stage3_level2", "completed")
    except subprocess.CalledProcessError as exc:
        state["status"] = "failed"
        state["finished_at"] = now()
        state["return_code"] = exc.returncode
        save_state(state)
        log(f"FAILED {exc}")
        return exc.returncode

    state["status"] = "completed"
    state["finished_at"] = now()
    save_state(state)
    log("primary track completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
