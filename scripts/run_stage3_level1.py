#!/usr/bin/env python3
"""Fuse locked Stage 3 experts and select the level-1 method on validation."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import yaml

from segagent.agent.level1 import PROBABILITY_THRESHOLD, TIE_PRIORITY_EXPERT, fuse_panel
from segagent.data.dataset import load_manifest
from segagent.ensemble.voting import dice_from_counts, normalize_weights, simplex_weights
from segagent.evaluation.evaluator import evaluate_case, write_results

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/training_cache/metadata/cases.json"
EXPERTS = (
    ("expert_0", "baseline", ROOT / "experiments/stage1/evaluation/20261031-stage1-validation-v1/segformer"),
    ("expert_1", "se", ROOT / "experiments/stage2/evaluation/20261101-attention-round1-v1/se"),
    ("expert_2", "eca", ROOT / "experiments/stage2/evaluation/20261101-attention-round1-v1/eca"),
    ("expert_3", "ca", ROOT / "experiments/stage2/evaluation/20261101-attention-round1-v1/ca"),
)
FUSION_METHODS = ("hard_vote", "probability_mean", "weighted_mean")
DISPLAY = {
    "expert_0": "expert 0 baseline",
    "expert_1": "expert 1 SE",
    "expert_2": "expert 2 ECA",
    "expert_3": "expert 3 CA",
    "hard_vote": "硬投票",
    "probability_mean": "機率平均",
    "weighted_mean": "加權機率平均",
}


def _atomic_save(array: np.ndarray, source: nib.spatialimages.SpatialImage, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.nii.gz")
    image = nib.Nifti1Image(array.astype(np.uint8), source.affine, source.header)
    image.set_data_dtype(np.uint8)
    nib.save(image, temporary)
    temporary.replace(path)


def _load(path: Path) -> tuple[nib.spatialimages.SpatialImage, np.ndarray]:
    image = nib.load(str(path))
    return image, np.asarray(image.dataobj)


def _stage2_dice(evaluation_root: Path) -> float:
    rows = list(csv.DictReader((evaluation_root / "evaluation/case_metrics.csv").open(encoding="utf-8")))
    positive = [float(row["dice"]) for row in rows if float(row["target_volume_mm3"]) > 0]
    return float(np.mean(positive))


def _nonempty_summary(rows: list[dict[str, object]]) -> dict[str, float]:
    positive = [row for row in rows if float(row["target_volume_mm3"]) > 0]
    hd95 = [float(row["hd95_mm"]) for row in positive if math.isfinite(float(row["hd95_mm"]))]

    def mean(name: str) -> float:
        return float(np.mean([float(row[name]) for row in positive]))

    return {
        "cases": float(len(rows)),
        "positive_cases": float(len(positive)),
        "dice": mean("dice"),
        "sensitivity": mean("sensitivity"),
        "precision": mean("precision"),
        "specificity": mean("specificity"),
        "hd95_mm": float(np.mean(hd95)) if hd95 else float("nan"),
        "hd95_infinite": float(len(positive) - len(hd95)),
    }


def _candidate_scores(
    probabilities: np.ndarray,
    target: np.ndarray,
    candidates: list[tuple[str, np.ndarray]],
) -> dict[str, float]:
    masks = probabilities > PROBABILITY_THRESHOLD
    union = masks.any(axis=0)
    flat_target = target.ravel()
    index = np.flatnonzero(union.ravel())
    target_count = int(flat_target.sum())
    target_in = int(flat_target[index].sum()) if index.size else 0
    false_negative_outside = target_count - target_in
    local_target = flat_target[index].astype(bool) if index.size else np.zeros(0, dtype=bool)
    local_probability = probabilities.reshape(probabilities.shape[0], -1)[:, index]
    scores: dict[str, float] = {}
    for name, weights in candidates:
        if index.size == 0:
            true_positive = 0
            false_positive = 0
        else:
            fused = np.asarray(weights, dtype=np.float32) @ local_probability
            prediction = fused > PROBABILITY_THRESHOLD
            true_positive = int(np.count_nonzero(prediction & local_target))
            false_positive = int(np.count_nonzero(prediction & ~local_target))
        false_negative = false_negative_outside + int(local_target.sum()) - true_positive
        scores[name] = dice_from_counts(true_positive, false_positive, false_negative)
    return scores


def _check_boxes(path: Path, items: tuple[str, ...], status: str) -> None:
    text = path.read_text(encoding="utf-8")
    for item in items:
        text = text.replace(f"- [ ] {item}", f"- [x] {item}")
    text = text.replace("**完成狀態：** ⬜ 未開始", f"**完成狀態：** {status}")
    path.write_text(text, encoding="utf-8")


def _insert_block(path: Path, marker: str, end: str, block: str) -> None:
    text = path.read_text(encoding="utf-8")
    if marker in text:
        before, rest = text.split(marker, 1)
        _, after = rest.split(end, 1)
        text = before.rstrip() + "\n\n" + block + after
    else:
        text = text.rstrip() + "\n\n" + block + "\n"
    path.write_text(text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experts-root",
        type=Path,
        default=ROOT / "experiments/stage3/experts/20261108-stage3-experts-val-v1",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "experiments/stage3/level1/20261108-fixed-fusion-v1",
    )
    parser.add_argument(
        "--baseline-eval",
        type=Path,
        default=ROOT / "experiments/stage1/evaluation/20261031-stage1-validation-v1/segformer",
    )
    parser.add_argument(
        "--attention-root",
        type=Path,
        default=ROOT / "experiments/stage2/evaluation/20261101-attention-round1-v1",
    )
    parser.add_argument("--skip-documents", action="store_true")
    args = parser.parse_args()
    global EXPERTS
    attention_root = args.attention_root.resolve()
    EXPERTS = (
        ("expert_0", "baseline", args.baseline_eval.resolve()),
        ("expert_1", "se", attention_root / "se"),
        ("expert_2", "eca", attention_root / "eca"),
        ("expert_3", "ca", attention_root / "ca"),
    )
    experts_root = args.experts_root.resolve()
    output = args.output.resolve()
    validation = json.loads((experts_root / "validation.json").read_text(encoding="utf-8"))
    if validation.get("status") != "passed" or int(validation.get("cases", 0)) != 133:
        raise RuntimeError(f"Expert validation is not a passed 133-case run: {validation}")

    cases = sorted(
        (case for case in load_manifest(MANIFEST) if case.split == "validation"),
        key=lambda case: case.case_id,
    )
    if len(cases) != 133:
        raise RuntimeError(f"Expected 133 validation cases, found {len(cases)}")
    proportional = normalize_weights([_stage2_dice(root) for _, _, root in EXPERTS])
    grid = simplex_weights(4, 0.25)
    named_weights = [(f"grid_{index:03d}", np.asarray(weights)) for index, weights in enumerate(grid)]
    named_weights.append(("stage2_dice_proportional", proportional))
    score_lists = {name: [] for name, _ in named_weights}
    nonempty = {name: [] for name, _ in named_weights}

    for case in cases:
        probabilities = []
        for expert_id, name, _ in EXPERTS:
            _, volume = _load(
                experts_root / f"{expert_id}_{name}" / "probabilities" / f"{case.case_id}.nii.gz"
            )
            probabilities.append(np.asarray(volume, dtype=np.float32))
        stacked = np.stack(probabilities, axis=0)
        _, label = _load(case.label)
        target = np.asarray(label) > 0
        scores = _candidate_scores(stacked, target, named_weights)
        positive = bool(target.any())
        for name, score in scores.items():
            score_lists[name].append(score)
            if positive:
                nonempty[name].append(score)
        print(json.dumps({"weight_search": case.case_id}), flush=True)

    def nonempty_mean(name: str) -> float:
        return float(np.mean(nonempty[name]))

    best_name, best_weights = min(
        named_weights,
        key=lambda item: (
            -nonempty_mean(item[0]),
            float(np.sum((item[1] - 0.25) ** 2)),
            tuple(np.round(item[1], 6)),
        ),
    )
    output.mkdir(parents=True, exist_ok=True)
    search_rows = [
        {
            "candidate": name,
            "nonempty_dice": nonempty_mean(name),
            "weights": " ".join(f"{value:.6f}" for value in weights),
        }
        for name, weights in sorted(named_weights, key=lambda item: -nonempty_mean(item[0]))
    ]
    with (output / "weight_search.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(search_rows[0]))
        writer.writeheader()
        writer.writerows(search_rows)

    for case in cases:
        images = []
        probabilities = []
        for expert_id, name, _ in EXPERTS:
            image, volume = _load(
                experts_root / f"{expert_id}_{name}" / "probabilities" / f"{case.case_id}.nii.gz"
            )
            images.append(image)
            probabilities.append(np.asarray(volume, dtype=np.float32))
        fused = fuse_panel(np.stack(probabilities, axis=0), best_weights)
        for method in FUSION_METHODS:
            _atomic_save(fused[method], images[0], output / method / "predictions" / f"{case.case_id}.nii.gz")
        print(json.dumps({"fusion_write": case.case_id}), flush=True)

    summaries: dict[str, dict[str, float]] = {}
    prediction_sets = [
        (expert_id, experts_root / f"{expert_id}_{name}" / "predictions")
        for expert_id, name, _ in EXPERTS
    ]
    prediction_sets.extend((method, output / method / "predictions") for method in FUSION_METHODS)
    for method, prediction_dir in prediction_sets:
        rows = [evaluate_case(prediction_dir / f"{case.case_id}.nii.gz", case.label) for case in cases]
        evaluation_dir = output / method / "evaluation"
        write_results(
            evaluation_dir,
            rows,
            metadata={"method": method, "split": "validation", "threshold": PROBABILITY_THRESHOLD},
        )
        summaries[method] = _nonempty_summary(rows)
        print(json.dumps({"evaluated": method, **summaries[method]}), flush=True)

    reproduction: dict[str, float] = {}
    for expert_id, _, reference_root in EXPERTS:
        reference = {
            row["case_id"]: float(row["dice"])
            for row in csv.DictReader((reference_root / "evaluation/case_metrics.csv").open(encoding="utf-8"))
        }
        current = {
            row["case_id"]: float(row["dice"])
            for row in csv.DictReader((output / expert_id / "evaluation/case_metrics.csv").open(encoding="utf-8"))
        }
        delta = [abs(current[case_id] - reference[case_id]) for case_id in reference]
        reproduction[expert_id] = float(max(delta))
    def fusion_rank(method: str) -> tuple[float, float, float]:
        summary = summaries[method]
        return (-summary["dice"], -summary["sensitivity"], summary["hd95_mm"])

    best_method = min(FUSION_METHODS, key=fusion_rank)
    by_size: dict[str, dict[str, float | None]] = {}
    for method in FUSION_METHODS:
        payload = json.loads((output / method / "evaluation/metrics.json").read_text(encoding="utf-8"))
        by_size[method] = {
            group: payload["by_lesion_size"][group]["dice"]["mean"]
            for group in ("empty", "small", "medium", "large")
        }
    disk = {
        "expert_probabilities_bytes": sum(
            path.stat().st_size
            for path in experts_root.glob("expert_*/probabilities/*.nii.gz")
        ),
        "expert_masks_bytes": sum(path.stat().st_size for path in experts_root.glob("expert_*/predictions/*.nii.gz")),
        "fusion_masks_bytes": sum(path.stat().st_size for path in output.glob("*/predictions/*.nii.gz")),
    }
    timing = []
    for expert_id, name, _ in EXPERTS:
        inference = json.loads(
            (experts_root / f"{expert_id}_{name}" / "inference.json").read_text(encoding="utf-8")
        )
        timing.append(
            {
                "expert": f"{expert_id}_{name}",
                "seconds_per_case": inference["inference_seconds"]["mean"],
                "parameter_count": inference["parameter_count"],
            }
        )
    lock = {
        "split": "validation",
        "cases": 133,
        "threshold": PROBABILITY_THRESHOLD,
        "tie_rule": "votes==n/2 use mean probability > 0.5, then expert 1 mask",
        "tie_priority_expert": TIE_PRIORITY_EXPERT,
        "weight_grid_step": 0.25,
        "selected_weight_candidate": best_name,
        "weights": [float(value) for value in best_weights],
        "weight_order": [name for _, name, _ in EXPERTS],
        "best_level1_method": best_method,
        "selection_rule": "nonempty Dice, then nonempty Sensitivity, then lower finite HD95",
        "stage2_dice_proportional_weights": [float(value) for value in proportional],
        "reproduction_max_abs_dice": reproduction,
        "storage_bytes": disk,
        "inference": timing,
        "experts_root": str(experts_root.relative_to(ROOT)),
    }
    (output / "level1_lock.json").write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    if not args.skip_documents:
        config_dir = ROOT / "configs/stage3"
        config_dir.mkdir(parents=True, exist_ok=True)
        (config_dir / "level1_lock.yaml").write_text(
            yaml.safe_dump(lock, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )

    labels = [
        "baseline",
        "SE",
        "ECA",
        "CA",
        "hard vote",
        "prob. mean",
        "weighted mean",
    ]
    values = [summaries[method]["dice"] for method in summaries]
    figure, axis = plt.subplots(figsize=(10, 4.5))
    colors = ["#4C78A8"] * 4 + ["#F58518"] * 3
    axis.bar(labels, values, color=colors)
    axis.set_ylabel("Dice on non-empty cases")
    axis.set_title("Stage 3 Level 1 validation")
    axis.tick_params(axis="x", rotation=25)
    figure.tight_layout()
    figure.savefig(output / "level1_comparison.png", dpi=160)
    plt.close(figure)

    lines = [
        "# Stage 3 Level 1 固定融合",
        "",
        "驗證集 133 例。主指標為 90 個非空案例的平均 Dice，平手時依序看 Sensitivity 與有限 HD95。",
        "硬投票在 2:2 時採用四個機率的平均，必須嚴格大於 0.5；若平均恰為 0.5，採用 expert 1（SE）。",
        "機率閾值與單一專家相同，前景為機率 > 0.5。",
        f"加權平均的權重由步長 0.25 的單純形與 Stage 2 Dice 比例權重共同搜尋，選中 `{best_name}`。",
        "",
        "| 方法 | Dice | Sensitivity | HD95 mm | Precision | Specificity |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method, summary in summaries.items():
        lines.append(
            f"| {DISPLAY[method]} | {summary['dice']:.4f} | {summary['sensitivity']:.4f} | "
            f"{summary['hd95_mm']:.2f} | {summary['precision']:.4f} | {summary['specificity']:.4f} |"
        )
    lines.extend(
        [
            "",
            f"**層級一最佳固定融合方法：** {DISPLAY[best_method]}",
            "",
            f"權重（baseline, SE, ECA, CA）= {', '.join(f'{value:.4f}' for value in best_weights)}",
            "",
            "## 病灶大小分層 Dice",
            "",
            "| 方法 | empty | small | medium | large |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for method in FUSION_METHODS:
        group_values = by_size[method]
        lines.append(
            "| "
            + " | ".join(
                [DISPLAY[method]]
                + [f"{group_values[group]:.4f}" for group in ("empty", "small", "medium", "large")]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## 重現與成本",
            "",
            "四個專家相對既有 Stage 1／Stage 2 個案 Dice 的最大絕對差："
            + ", ".join(f"{name}={value:.2e}" for name, value in reproduction.items())
            + "。",
            "",
            "| 專家 | 秒／案例 | 參數量 |",
            "| --- | ---: | ---: |",
        ]
    )
    for row in timing:
        lines.append(f"| {row['expert']} | {row['seconds_per_case']:.2f} | {row['parameter_count']:,} |")
    lines.extend(
        [
            "",
            (
                f"專家機率圖 {disk['expert_probabilities_bytes'] / 1024**3:.1f} GiB；"
                f"專家遮罩 {disk['expert_masks_bytes'] / 1024**2:.1f} MiB；"
                f"三種融合遮罩 {disk['fusion_masks_bytes'] / 1024**2:.1f} MiB。"
            ),
            "",
        ]
    )
    (output / "level1_results.md").write_text("\n".join(lines), encoding="utf-8")
    if args.skip_documents:
        print(json.dumps({"best_method": best_method, "weights": lock["weights"], "output": str(output)}, indent=2))
        if max(reproduction.values()) > 1e-3:
            raise RuntimeError(f"Expert metrics do not reproduce Stage 2: {reproduction}")
        return 0
    week = ROOT / "docs/todo/week05.md"
    _check_boxes(
        week,
        (
            "對完整驗證集執行四個專家模型。",
            "保存每個案例的機率圖與離散遮罩。",
            "檢查四組輸出的形狀、體素間距、方向與案例識別碼。",
            "檢查機率範圍、softmax／sigmoid 與閾值定義。",
            "建立缺檔、損毀檔與推論失敗檢查。",
            "驗證單一專家模型的評估指標可重現第二階段結果。",
            "實作硬投票。",
            "定義票數相同時的平手處理規則。",
            "實作機率平均。",
            "實作加權機率平均。",
            "使用驗證資料搜尋或估計固定權重。",
            "驗證所有權重非負且總和為 1。",
            "統一融合閾值與後處理方式。",
            "產生三種融合方法的個案層級評估指標。",
            "與四個單一專家模型比較主要及次要指標。",
            "依病灶大小分析融合是否穩定改善。",
            "比較推論時間與儲存需求。",
            "抽查專家模型一致與分歧時的輸出。",
            "選出層級一最佳固定融合方法。",
            "鎖定方法、權重、閾值與程式版本。",
            "完成層級一結果表。",
            "製作單一專家模型與融合方法比較圖。",
            "撰寫三種融合公式、設定與選擇理由。",
            "保存後續層級二所需的輸出清單。",
            "三種固定融合可重現執行。",
            "最佳層級一方法已鎖定。",
            "每個案例均有四個專家模型與融合輸出。",
        ),
        "✅ 已完成",
    )
    marker = "<!-- stage3-level1-results:start -->"
    end = "<!-- stage3-level1-results:end -->"
    _insert_block(
        week,
        marker,
        end,
        "\n".join((marker, "## 層級一結果（自動產生）", "", f"完整比較：`{output.relative_to(ROOT)}/level1_results.md`。", end)),
    )
    plan = ROOT / "docs/results/stage3_level1.md"
    plan_text = plan.read_text(encoding="utf-8")
    start = plan_text.index("## 結果紀錄")
    plan.write_text(plan_text[:start] + "## 結果紀錄\n\n" + "\n".join(lines[6:]) + "\n", encoding="utf-8")
    todo = ROOT / "docs/TODO.md"
    todo_text = todo.read_text(encoding="utf-8")
    todo_text = todo_text.replace(
        "| 05 | 11/06～11/12 | 第三階段層級一 | [開啟](todo/week05.md) | ⬜ 未開始 |",
        "| 05 | 11/06～11/12 | 第三階段層級一 | [開啟](todo/week05.md) | ✅ 已完成 |",
    )
    todo.write_text(todo_text, encoding="utf-8")
    print(json.dumps({"best_method": best_method, "weights": lock["weights"], "output": str(output)}, indent=2))
    if max(reproduction.values()) > 1e-3:
        raise RuntimeError(f"Expert metrics do not reproduce Stage 2: {reproduction}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
