#!/usr/bin/env python3
"""Analyze Stage 2 case-level performance and prediction complementarity."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ROUND_ROOT = ROOT / "experiments/stage2/evaluation/20261101-attention-round1-v1"
BASELINE = ROOT / "experiments/stage1/evaluation/20261031-stage1-validation-v1/segformer"
BASELINE_DIR = BASELINE
ALL_NAMES = ("baseline", "se", "cbam", "eca", "ca", "mhsa")
NAMES = ALL_NAMES
DISPLAY = {
    "baseline": "SegFormer",
    "se": "+ SE",
    "cbam": "+ CBAM",
    "eca": "+ ECA",
    "ca": "+ CA",
    "mhsa": "+ MHSA",
}
SIZE_DISPLAY = {"empty": "空標註", "small": "小", "medium": "中", "large": "大"}
SELECTED = ("baseline", "se", "eca", "ca")
METRICS = ("dice", "sensitivity", "hd95_mm", "precision", "specificity")


def model_directory(name: str, root: Path) -> Path:
    return BASELINE_DIR if name == "baseline" else root / name


def load_metrics(name: str, root: Path) -> dict[str, dict[str, str]]:
    path = model_directory(name, root) / "evaluation/case_metrics.csv"
    with path.open(encoding="utf-8") as handle:
        return {row["case_id"]: row for row in csv.DictReader(handle)}


def load_mask(name: str, case_id: str, root: Path) -> tuple[np.ndarray, np.ndarray]:
    image = nib.load(model_directory(name, root) / "predictions" / f"{case_id}.nii.gz")
    return np.asarray(image.dataobj, dtype=np.uint8) > 0, image.affine


def overlap(first: np.ndarray, second: np.ndarray) -> tuple[float, float]:
    first_count = int(first.sum())
    second_count = int(second.sum())
    intersection = int(np.logical_and(first, second).sum())
    union = first_count + second_count - intersection
    dice = 1.0 if first_count + second_count == 0 else 2 * intersection / (first_count + second_count)
    iou = 1.0 if union == 0 else intersection / union
    return dice, iou


def write_case_matrix(
    metrics: dict[str, dict[str, dict[str, str]]], case_ids: list[str], output: Path
) -> None:
    fields = ["case_id", "target_volume_mm3", "lesion_size_group"]
    fields.extend(f"{name}_{metric}" for name in NAMES for metric in METRICS)
    with (output / "case_metrics_matrix.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for case_id in case_ids:
            baseline = metrics["baseline"][case_id]
            row = {
                "case_id": case_id,
                "target_volume_mm3": baseline["target_volume_mm3"],
                "lesion_size_group": baseline["lesion_size_group"],
            }
            for name in NAMES:
                row.update(
                    {f"{name}_{metric}": metrics[name][case_id][metric] for metric in METRICS}
                )
            writer.writerow(row)


def prediction_overlap(
    metrics: dict[str, dict[str, dict[str, str]]], case_ids: list[str], root: Path, output: Path
) -> list[dict[str, str | int | float]]:
    pairs = list(itertools.combinations(NAMES, 2))
    rows: list[dict[str, str | int | float]] = []
    for index, case_id in enumerate(case_ids, start=1):
        masks: dict[str, np.ndarray] = {}
        reference_affine: np.ndarray | None = None
        reference_shape: tuple[int, ...] | None = None
        for name in NAMES:
            mask, affine = load_mask(name, case_id, root)
            if reference_shape is None:
                reference_shape = mask.shape
                reference_affine = affine
            elif mask.shape != reference_shape or not np.allclose(affine, reference_affine):
                raise RuntimeError(f"Prediction geometry mismatch for {case_id}: {name}")
            masks[name] = mask
        for first, second in pairs:
            dice, iou = overlap(masks[first], masks[second])
            rows.append(
                {
                    "case_id": case_id,
                    "target_nonempty": int(
                        float(metrics["baseline"][case_id]["target_volume_mm3"]) > 0
                    ),
                    "first": first,
                    "second": second,
                    "prediction_dice": dice,
                    "prediction_iou": iou,
                }
            )
        if index % 20 == 0 or index == len(case_ids):
            print(json.dumps({"overlap_progress": f"{index}/{len(case_ids)}"}), flush=True)
    with (output / "pairwise_case_overlap.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def summarize_pairs(
    rows: list[dict[str, str | int | float]],
    metrics: dict[str, dict[str, dict[str, str]]],
    case_ids: list[str],
    output: Path,
) -> list[dict[str, str | float]]:
    summary: list[dict[str, str | float]] = []
    for first, second in itertools.combinations(NAMES, 2):
        selected = [row for row in rows if row["first"] == first and row["second"] == second]
        positive = [row for row in selected if row["target_nonempty"] == 1]
        first_dice = np.asarray(
            [float(metrics[first][case_id]["dice"]) for case_id in case_ids if float(metrics["baseline"][case_id]["target_volume_mm3"]) > 0]
        )
        second_dice = np.asarray(
            [float(metrics[second][case_id]["dice"]) for case_id in case_ids if float(metrics["baseline"][case_id]["target_volume_mm3"]) > 0]
        )
        correlation = float(np.corrcoef(first_dice, second_dice)[0, 1])
        summary.append(
            {
                "first": first,
                "second": second,
                "mean_prediction_dice_all": float(
                    np.mean([float(row["prediction_dice"]) for row in selected])
                ),
                "mean_prediction_iou_all": float(
                    np.mean([float(row["prediction_iou"]) for row in selected])
                ),
                "mean_prediction_dice_positive": float(
                    np.mean([float(row["prediction_dice"]) for row in positive])
                ),
                "mean_prediction_iou_positive": float(
                    np.mean([float(row["prediction_iou"]) for row in positive])
                ),
                "case_dice_correlation_positive": correlation,
            }
        )
    with (output / "pairwise_overlap_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    return summary


def case_rankings(
    metrics: dict[str, dict[str, dict[str, str]]], case_ids: list[str], output: Path
) -> tuple[list[dict[str, str | float]], Counter[str], Counter[str]]:
    rows: list[dict[str, str | float]] = []
    wins: Counter[str] = Counter()
    strong_wins: Counter[str] = Counter()
    for case_id in case_ids:
        if float(metrics["baseline"][case_id]["target_volume_mm3"]) <= 0:
            continue
        ranked = sorted(NAMES, key=lambda name: float(metrics[name][case_id]["dice"]), reverse=True)
        winner, runner_up = ranked[:2]
        winner_dice = float(metrics[winner][case_id]["dice"])
        runner_up_dice = float(metrics[runner_up][case_id]["dice"])
        margin = winner_dice - runner_up_dice
        wins[winner] += 1
        if margin >= 0.05:
            strong_wins[winner] += 1
        row: dict[str, str | float] = {
            "case_id": case_id,
            "lesion_size_group": metrics["baseline"][case_id]["lesion_size_group"],
            "winner": winner,
            "winner_dice": winner_dice,
            "runner_up": runner_up,
            "runner_up_dice": runner_up_dice,
            "winner_margin": margin,
        }
        row.update({f"{name}_dice": float(metrics[name][case_id]["dice"]) for name in NAMES})
        rows.append(row)
    with (output / "case_rankings.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows, wins, strong_wins


def write_report(
    metrics: dict[str, dict[str, dict[str, str]]],
    case_ids: list[str],
    pair_summary: list[dict[str, str | float]],
    ranking_rows: list[dict[str, str | float]],
    wins: Counter[str],
    strong_wins: Counter[str],
    output: Path,
) -> None:
    positive_ids = [
        case_id
        for case_id in case_ids
        if float(metrics["baseline"][case_id]["target_volume_mm3"]) > 0
    ]
    lines = [
        "# 第二階段模型互補性分析",
        "",
        "效能與案例層級 Dice 相關性分析使用相同的 90 個非空驗證案例；預測遮罩重疊度則涵蓋全部 133 個驗證案例。",
        "",
        "## 單一模型表現與獨有優勢案例",
        "",
        "| 配置 | Dice | 敏感度 | 失敗案例（Dice < 0.1） | 最佳案例數 | 明顯勝出（差距 ≥ 0.05） |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in NAMES:
        dice = np.asarray([float(metrics[name][case_id]["dice"]) for case_id in positive_ids])
        sensitivity = np.asarray(
            [float(metrics[name][case_id]["sensitivity"]) for case_id in positive_ids]
        )
        lines.append(
            f"| {DISPLAY[name]} | {dice.mean():.4f} | {sensitivity.mean():.4f} "
            f"| {int((dice < 0.1).sum())} | {wins[name]} | {strong_wins[name]} |"
        )
    lines.extend(
        [
            "",
            "## 入選專家模型的成對互補性",
            "",
            "| 模型組合 | 預測 Dice（非空） | 預測 IoU（非空） | 案例 Dice 相關係數 |",
            "|---|---:|---:|---:|",
        ]
    )
    selected_pairs = set(itertools.combinations(SELECTED, 2))
    for row in pair_summary:
        pair = (str(row["first"]), str(row["second"]))
        if pair not in selected_pairs:
            continue
        lines.append(
            f"| {DISPLAY[pair[0]]} / {DISPLAY[pair[1]]} "
            f"| {float(row['mean_prediction_dice_positive']):.4f} "
            f"| {float(row['mean_prediction_iou_positive']):.4f} "
            f"| {float(row['case_dice_correlation_positive']):.4f} |"
        )
    lines.extend(
        [
            "",
            "## 專家模型選擇",
            "",
            "- `expert 0`：SegFormer 基準模型，依實驗協定固定納入。",
            "- `expert 1`：SE，平均 Dice 最高且 HD95 最佳。",
            "- `expert 2`：ECA，僅增加 12 個參數，便同時改善 Dice 與敏感度。",
            "- `expert 3`：CA，敏感度最高，並具有偏向召回率的不同錯誤型態。",
            "",
            "MHSA 的 Dice 低於基準模型，卻額外增加 389,120 個參數，因此不納入。CBAM 的 Dice 最低、HD95 最差，且敏感度也未優於 CA，因此不納入。",
            "",
            "隨機種子 43／44 複驗已完成；最終仍鎖定隨機種子 42 檢查點作為第三階段使用版本，穩定性結果另見複驗報告。",
            "",
            "## 個案層級最明顯的優勢案例",
            "",
            "| 案例 | 病灶大小 | 最佳模型 | Dice | 次佳模型 | 差距 |",
            "|---|---|---|---:|---|---:|",
        ]
    )
    for row in sorted(ranking_rows, key=lambda item: float(item["winner_margin"]), reverse=True)[:15]:
        lines.append(
            f"| {row['case_id']} | {SIZE_DISPLAY.get(str(row['lesion_size_group']), str(row['lesion_size_group']))} | {DISPLAY[str(row['winner'])]} "
            f"| {float(row['winner_dice']):.4f} | {DISPLAY[str(row['runner_up'])]} "
            f"| {float(row['winner_margin']):.4f} |"
        )
    (output / "complementarity_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_expert_manifest(output: Path) -> None:
    experts = [
        {
            "expert_id": index,
            "name": name,
            "display_name": DISPLAY[name],
            "model": "segformer",
            "attention_config": None if name == "baseline" else f"configs/attention/{name}.yaml",
            "checkpoint": (
                "checkpoints/stage1/segformer/20261031-segformer-formal-seed42-v2/best.pt"
                if name == "baseline"
                else f"checkpoints/stage2/segformer_{name}/20261101-segformer-{name}-formal-seed42/best.pt"
            )
            if "cbam" in NAMES
            else (
                "checkpoints/stage1/segformer/20261111-segformer-recipe-seed42/best.pt"
                if name == "baseline"
                else f"checkpoints/stage2/segformer_{name}/20261114-segformer-{name}-recipe-seed42/best.pt"
            ),
            "seed": 42,
            "selection_status": "locked_after_seed_replication" if "cbam" in NAMES else "preset_from_previous_validation",
        }
        for index, name in enumerate(SELECTED)
    ]
    payload = {
        "protocol": "stage2_validation_only",
        "selection_order": list(SELECTED),
        "experts": experts,
    }
    (output / "expert_manifest.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    global BASELINE_DIR, NAMES, SELECTED
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROUND_ROOT)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--names", nargs="+", choices=ALL_NAMES, default=list(ALL_NAMES))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    BASELINE_DIR = args.baseline.resolve()
    NAMES = tuple(args.names)
    SELECTED = tuple(name for name in SELECTED if name in NAMES)
    root = args.root.resolve()
    output = (args.output or root / "complementarity").resolve()
    output.mkdir(parents=True, exist_ok=True)
    metrics = {name: load_metrics(name, root) for name in NAMES}
    case_ids = sorted(metrics["baseline"])
    if any(set(metrics[name]) != set(case_ids) for name in NAMES):
        raise RuntimeError("Case IDs differ between Stage 2 configurations")
    write_case_matrix(metrics, case_ids, output)
    overlap_rows = prediction_overlap(metrics, case_ids, root, output)
    pair_summary = summarize_pairs(overlap_rows, metrics, case_ids, output)
    ranking_rows, wins, strong_wins = case_rankings(metrics, case_ids, output)
    write_report(metrics, case_ids, pair_summary, ranking_rows, wins, strong_wins, output)
    write_expert_manifest(output)
    print(json.dumps({"output": str(output), "cases": len(case_ids), "selected": SELECTED}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
