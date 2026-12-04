#!/usr/bin/env python3
"""Compute expert features and evaluate the Stage 3 level-2 rule cascade."""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import yaml

from segagent.agent.level1 import subset_weighted_mask
from segagent.agent.level2 import RuleThresholds, decide_case
from segagent.data.dataset import load_manifest
from segagent.ensemble.consistency import cross_expert_features
from segagent.ensemble.uncertainty import SMALL_COMPONENT_MM3, expert_features
from segagent.ensemble.voting import threshold_mask
from segagent.evaluation.evaluator import evaluate_case, write_results

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/training_cache/metadata/cases.json"
EXPERTS = (
    (0, "baseline"),
    (1, "se"),
    (2, "eca"),
    (3, "ca"),
)
ABLATIONS = {
    "v1": {},
    "without_high_agreement": {"use_high_agreement": False},
    "without_volume_outlier": {"use_volume_outlier": False},
    "without_tiny_components": {"use_tiny_components": False},
    "without_low_confidence": {"use_low_confidence": False},
    "without_high_disagreement": {"use_high_disagreement": False},
}


def _load(path: Path) -> tuple[nib.spatialimages.SpatialImage, np.ndarray]:
    image = nib.load(str(path))
    return image, np.asarray(image.dataobj)


def _save_mask(array: np.ndarray, source: nib.spatialimages.SpatialImage, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.nii.gz")
    image = nib.Nifti1Image(array.astype(np.uint8), source.affine, source.header)
    image.set_data_dtype(np.uint8)
    nib.save(image, temporary)
    temporary.replace(path)


def _quantile(values: list[float], quantile: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=np.float64), quantile))


def _summary(rows: list[dict[str, object]]) -> dict[str, float]:
    positive = [row for row in rows if float(row["target_volume_mm3"]) > 0]
    hd95 = [float(row["hd95_mm"]) for row in positive if math.isfinite(float(row["hd95_mm"]))]

    def mean(name: str) -> float:
        return float(np.mean([float(row[name]) for row in positive]))

    return {
        "dice": mean("dice"),
        "sensitivity": mean("sensitivity"),
        "precision": mean("precision"),
        "specificity": mean("specificity"),
        "hd95_mm": float(np.mean(hd95)) if hd95 else float("nan"),
    }


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _check_boxes(path: Path, items: tuple[str, ...], status: str) -> None:
    text = path.read_text(encoding="utf-8")
    for item in items:
        text = text.replace(f"- [ ] {item}", f"- [x] {item}")
    text = text.replace("**完成狀態：** ⬜ 未開始", f"**完成狀態：** {status}")
    path.write_text(text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experts-root",
        type=Path,
        default=ROOT / "experiments/stage3/experts/20261108-stage3-experts-val-v1",
    )
    parser.add_argument(
        "--level1",
        type=Path,
        default=ROOT / "experiments/stage3/level1/20261108-fixed-fusion-v1",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "experiments/stage3/level2/20261108-rules-v1",
    )
    parser.add_argument("--skip-documents", action="store_true")
    args = parser.parse_args()
    experts_root = args.experts_root.resolve()
    level1 = args.level1.resolve()
    output = args.output.resolve()
    lock = json.loads((level1 / "level1_lock.json").read_text(encoding="utf-8"))
    method = str(lock["best_level1_method"])
    weights = np.asarray(lock["weights"], dtype=np.float64)
    cases = sorted(
        (case for case in load_manifest(MANIFEST) if case.split == "validation"),
        key=lambda case: case.case_id,
    )
    expert_rows: list[dict[str, object]] = []
    cross_rows: list[dict[str, object]] = []
    stored: list[dict[str, object]] = []
    for case in cases:
        images = []
        probabilities = []
        for expert_id, name in EXPERTS:
            image, volume = _load(
                experts_root / f"expert_{expert_id}_{name}" / "probabilities" / f"{case.case_id}.nii.gz"
            )
            images.append(image)
            probabilities.append(np.asarray(volume, dtype=np.float32))
        stacked = np.stack(probabilities, axis=0)
        spacing = tuple(float(value) for value in images[0].header.get_zooms()[:3])
        masks = threshold_mask(stacked)
        features = [
            expert_features(expert_id, name, stacked[index], masks[index], spacing)
            for index, (expert_id, name) in enumerate(EXPERTS)
        ]
        cross = cross_expert_features(masks, tuple(name for _, name in EXPERTS), spacing)
        for feature in features:
            expert_rows.append({"case_id": case.case_id, **feature.to_dict()})
        cross_rows.append({"case_id": case.case_id, **cross.to_dict()})
        stored.append(
            {
                "case_id": case.case_id,
                "features": features,
                "mean_pairwise_dice": cross.mean_pairwise_dice,
                "union_voxels": cross.union_voxels,
                "confidence": float(np.mean([item.lesion_mean_probability for item in features])),
                "volume_ratio": cross.volume_ratio_max_median,
                "max_small_components": max(item.small_component_count for item in features),
            }
        )
        print(json.dumps({"features": case.case_id}), flush=True)

    active = [row for row in stored if int(row["union_voxels"]) > 0]
    high = _quantile([float(row["mean_pairwise_dice"]) for row in active], 0.60)
    low = _quantile([float(row["mean_pairwise_dice"]) for row in active], 0.20)
    if low >= high:
        low = max(0.0, high - 0.05)
    thresholds = RuleThresholds(
        high_agreement_dice=high,
        low_agreement_dice=low,
        low_confidence=_quantile([float(row["confidence"]) for row in active], 0.20),
        volume_ratio=max(2.0, _quantile([float(row["volume_ratio"]) for row in active], 0.90)),
        small_component_count=max(
            3,
            math.ceil(_quantile([float(row["max_small_components"]) for row in active], 0.90)),
        ),
    )
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "expert_features.csv", expert_rows)
    _write_csv(output / "cross_features.csv", cross_rows)
    rules = {
        "version": "v1",
        "fit_split": "validation",
        "small_component_mm3": SMALL_COMPONENT_MM3,
        "thresholds": thresholds.to_dict(),
        "priority": [
            "all_empty",
            "high_agreement",
            "high_disagreement",
            "volume_or_tiny_exclusion",
            "low_confidence",
            "default_level1",
        ],
        "level1_method": method,
        "level1_weights": [float(value) for value in weights],
        "reliability_order": ["se", "eca", "baseline", "ca"],
        "notes": "閾值由同一驗證集的分布決定；測試集未使用。",
    }
    (output / "rules_v1.yaml").write_text(yaml.safe_dump(rules, allow_unicode=True, sort_keys=False), encoding="utf-8")
    if not args.skip_documents:
        config_dir = ROOT / "configs/stage3"
        config_dir.mkdir(parents=True, exist_ok=True)
        (config_dir / "level2_rules_v1.yaml").write_text(
            yaml.safe_dump(rules, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )

    decisions: list[dict[str, object]] = []
    summaries: dict[str, dict[str, float]] = {}
    review_counts: dict[str, int] = {}
    for ablation, flags in ABLATIONS.items():
        decision_rows: list[dict[str, object]] = []
        for case in cases:
            row = next(item for item in stored if item["case_id"] == case.case_id)
            decision = decide_case(
                row["features"],
                float(row["mean_pairwise_dice"]),
                int(row["union_voxels"]),
                thresholds,
                **flags,
            )
            destination = output / ablation / "predictions" / f"{case.case_id}.nii.gz"
            level1_path = level1 / method / "predictions" / f"{case.case_id}.nii.gz"
            if decision.source == "level1":
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(level1_path, destination)
            elif decision.source == "empty":
                image, volume = _load(level1_path)
                _save_mask(np.zeros(volume.shape, dtype=np.uint8), image, destination)
            elif decision.source.startswith("expert:"):
                expert_name = decision.source.split(":", 1)[1]
                expert_id = next(expert_id for expert_id, name in EXPERTS if name == expert_name)
                source = experts_root / f"expert_{expert_id}_{expert_name}" / "predictions" / f"{case.case_id}.nii.gz"
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, destination)
            elif decision.source == "weighted_subset":
                probabilities = []
                image = None
                for expert_id, name in EXPERTS:
                    image, volume = _load(
                        experts_root / f"expert_{expert_id}_{name}" / "probabilities" / f"{case.case_id}.nii.gz"
                    )
                    probabilities.append(np.asarray(volume, dtype=np.float32))
                mask = subset_weighted_mask(np.stack(probabilities, axis=0), weights, decision.expert_ids)
                assert image is not None
                _save_mask(mask, image, destination)
            else:
                raise RuntimeError(f"Unknown rule source {decision.source}")
            record = {
                "case_id": case.case_id,
                "source": decision.source,
                "expert_ids": " ".join(str(expert_id) for expert_id in decision.expert_ids),
                "triggered": "|".join(decision.triggered),
                "review": int(decision.review),
                "reason": decision.reason,
            }
            decision_rows.append(record)
        if ablation == "v1":
            decisions = decision_rows
            _write_csv(output / "decisions.csv", decision_rows)
        rows = [evaluate_case(output / ablation / "predictions" / f"{case.case_id}.nii.gz", case.label) for case in cases]
        write_results(output / ablation / "evaluation", rows, metadata={"ablation": ablation, "split": "validation"})
        summaries[ablation] = _summary(rows)
        review_counts[ablation] = sum(int(row["review"]) for row in decision_rows)
        print(json.dumps({"ablation": ablation, **summaries[ablation], "review": review_counts[ablation]}), flush=True)

    level1_rows = {
        row["case_id"]: row
        for row in csv.DictReader((level1 / method / "evaluation/case_metrics.csv").open(encoding="utf-8"))
    }
    v1_rows = {
        row["case_id"]: row
        for row in csv.DictReader((output / "v1/evaluation/case_metrics.csv").open(encoding="utf-8"))
    }
    compared = []
    for case_id, row in v1_rows.items():
        compared.append(
            {
                "case_id": case_id,
                "delta_dice": float(row["dice"]) - float(level1_rows[case_id]["dice"]),
                "source": next(item["source"] for item in decisions if item["case_id"] == case_id),
                "triggered": next(item["triggered"] for item in decisions if item["case_id"] == case_id),
                "dice": float(row["dice"]),
                "level1_dice": float(level1_rows[case_id]["dice"]),
            }
        )
    compared.sort(key=lambda item: float(item["delta_dice"]), reverse=True)
    _write_csv(output / "case_delta_vs_level1.csv", compared)

    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist([float(row["mean_pairwise_dice"]) for row in stored], bins=20, color="#4C78A8")
    axes[0].axvline(thresholds.high_agreement_dice, color="#F58518", label="high agreement")
    axes[0].axvline(thresholds.low_agreement_dice, color="#E45756", label="high disagreement")
    axes[0].set_title("Mean pairwise Dice")
    axes[0].legend()
    axes[1].hist([float(row["confidence"]) for row in stored], bins=20, color="#54A24B")
    axes[1].axvline(thresholds.low_confidence, color="#E45756", label="low confidence")
    axes[1].set_title("Mean lesion confidence")
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(output / "feature_distribution.png", dpi=160)
    plt.close(figure)

    trigger_counts: dict[str, int] = {}
    for row in decisions:
        for name in str(row["triggered"]).split("|"):
            trigger_counts[name] = trigger_counts.get(name, 0) + 1
    dictionary = "\n".join(
        [
            "# 特徵字典",
            "",
            "| 名稱 | 公式 | 空預測時的值 |",
            "| --- | --- | --- |",
            "| lesion_mean_probability | 預測前景內機率平均 | 0 |",
            "| lesion_p50_probability / lesion_p90_probability | 前景機率分位數 | 0 |",
            "| lesion_max_probability | 前景內最大機率 | 0 |",
            "| volume_max_probability | 全圖最大機率 | 全圖最大值 |",
            "| volume_mm3 | 前景體素數 × 體素體積 | 0 |",
            "| component_count | 面相鄰（6 連通）元件數 | 0 |",
            "| component_volumes_mm3 | 各元件體積，由大到小，以空白分隔 | 空字串 |",
            f"| small_component_count | 體積 < {SMALL_COMPONENT_MM3:.0f} mm³ 的元件數 | 0 |",
            "| probability_mean / probability_std | 全圖機率平均與標準差 | 全圖統計 |",
            "| entropy_mean | 全圖二元熵平均，機率裁切到 [1e-6, 1-1e-6] | 全圖統計 |",
            "| pair_dice / pair_iou | 依專家名稱排序後的兩兩重疊；兩者皆空為 1 | 1 |",
            "| intersection_over_union | 四個遮罩交集體素 / 聯集體素；皆空為 1 | 1 |",
            "| union_over_intersection | 聯集 / 交集；交集為 0 且聯集大於 0 時為 inf | 1 |",
            "| disagreement_fraction | 聯集中非全體一致的體素比例 | 0 |",
            "| volume_ratio_max_median | 正體積專家的最大體積 / 中位數 | 1 |",
            "",
        ]
    )
    (output / "feature_dictionary.md").write_text(dictionary, encoding="utf-8")
    gain = compared[:8]
    loss = list(reversed(compared[-8:]))
    report = [
        "# Stage 3 Level 2 規則式系統 v1",
        "",
        "閾值取自驗證集中至少一位專家有前景的案例，測試集沒有參與。",
        "",
        "## 規則流程",
        "",
        "```text",
        "四個專家機率圖與遮罩",
        "        │",
        "        ▼",
        "計算單一專家與跨專家特徵",
        "        │",
        "        ▼",
        "皆空 → 空遮罩",
        "        │",
        "        ▼",
        "平均成對 Dice ≥ 高一致閾值 → 層級一",
        "        │",
        "        ▼",
        "排除體積異常與微小元件過多的專家",
        "        │",
        "        ▼",
        "平均成對 Dice ≤ 高分歧閾值 → 可靠度最高的留用專家，並標記審查",
        "低信心時不採用單一專家，改回層級一",
        "        │",
        "        ▼",
        "其餘排除案例 → 重正規化權重；只剩一人且低信心則回退層級一",
        "        │",
        "        ▼",
        "低信心 → 層級一並標記審查；否則維持層級一",
        "```",
        "",
        "## 閾值",
        "",
        "| 閾值 | 值 |",
        "| --- | ---: |",
        f"| 高一致平均成對 Dice | {thresholds.high_agreement_dice:.4f} |",
        f"| 高分歧平均成對 Dice | {thresholds.low_agreement_dice:.4f} |",
        f"| 低信心 | {thresholds.low_confidence:.4f} |",
        f"| 體積比 | {thresholds.volume_ratio:.4f} |",
        f"| 最小異常體積 mm³ | {thresholds.min_outlier_mm3:.1f} |",
        f"| 微小元件數 | {thresholds.small_component_count} |",
        "",
        "## 與層級一比較（非空案例）",
        "",
        "| 版本 | Dice | Sensitivity | HD95 mm | Precision | Specificity | 審查案例 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    level1_summary = _summary(list(level1_rows.values()))
    report.append(
        f"| 層級一 {method} | {level1_summary['dice']:.4f} | {level1_summary['sensitivity']:.4f} | "
        f"{level1_summary['hd95_mm']:.2f} | {level1_summary['precision']:.4f} | "
        f"{level1_summary['specificity']:.4f} | 不適用 |"
    )
    for ablation, summary in summaries.items():
        report.append(
            f"| {ablation} | {summary['dice']:.4f} | {summary['sensitivity']:.4f} | "
            f"{summary['hd95_mm']:.2f} | {summary['precision']:.4f} | {summary['specificity']:.4f} | "
            f"{review_counts[ablation]} |"
        )
    report.extend(["", "## v1 規則觸發次數", "", "| 規則 | 案例數 |", "| --- | ---: |"])
    for name, count in sorted(trigger_counts.items(), key=lambda item: (-item[1], item[0])):
        report.append(f"| {name} | {count} |")
    report.extend(["", "## 相對層級一 Dice 提升最多的案例", "", "| 案例 | Δ Dice | 來源 | 觸發 |", "| --- | ---: | --- | --- |"])
    for row in gain:
        report.append(f"| {row['case_id']} | {row['delta_dice']:+.4f} | {row['source']} | {row['triggered']} |")
    report.extend(["", "## 相對層級一 Dice 下降最多的案例", "", "| 案例 | Δ Dice | 來源 | 觸發 |", "| --- | ---: | --- | --- |"])
    for row in loss:
        report.append(f"| {row['case_id']} | {row['delta_dice']:+.4f} | {row['source']} | {row['triggered']} |")
    report.append("")
    (output / "level2_results.md").write_text("\n".join(report), encoding="utf-8")
    if args.skip_documents:
        print(json.dumps({"v1": summaries["v1"], "review": review_counts["v1"], "output": str(output)}, indent=2))
        return 0

    week = ROOT / "docs/todo/week06.md"
    _check_boxes(
        week,
        (
            "定義信心分數的計算方式。",
            "計算病灶內平均、分位數與最大機率。",
            "計算病灶體積。",
            "計算連通元件數量與各元件體積。",
            "計算機率平均值、標準差與熵。",
            "對空預測定義一致且不會報錯的特徵值。",
            "將每個專家模型的特徵輸出成結構化表格。",
            "計算所有專家模型配對的 Dice。",
            "計算所有專家模型配對的 IoU。",
            "計算所有遮罩的聯集／交集比例。",
            "定義並計算體素層級分歧。",
            "定義個案層級分歧摘要。",
            "驗證特徵不受專家模型順序影響。",
            "視覺化特徵分布與異常值。",
            "由驗證資料分布制定高／低信心分數範圍。",
            "制定病灶體積異常規則。",
            "制定微小連通元件過多的規則。",
            "制定高一致性與高分歧規則。",
            "定義規則優先順序與衝突處理。",
            "定義備援處理與需要人工審查的條件。",
            "為每個案例輸出觸發規則、選擇來源與理由。",
            "完成 v1 驗證評估並與層級一比較。",
            "建立特徵字典，記錄名稱、公式與範圍。",
            "繪製規則流程圖。",
            "保存閾值與規則設定檔。",
            "整理 v1 成功與失敗案例。",
            "每個驗證案例均有完整特徵。",
            "規則式系統 v1 能穩定輸出結果與觸發紀錄。",
            "v1 與層級一可使用同一評估流程比較。",
        ),
        "✅ 已完成",
    )
    marker = "<!-- stage3-level2-results:start -->"
    end = "<!-- stage3-level2-results:end -->"
    block = "\n".join(
        (marker, "## 層級二結果（自動產生）", "", f"完整比較：`{output.relative_to(ROOT)}/level2_results.md`。", end)
    )
    text = week.read_text(encoding="utf-8")
    if marker in text:
        before, rest = text.split(marker, 1)
        _, after = rest.split(end, 1)
        text = before.rstrip() + "\n\n" + block + after
    else:
        text = text.rstrip() + "\n\n" + block + "\n"
    week.write_text(text, encoding="utf-8")
    plan = ROOT / "docs/results/stage3_level2.md"
    plan_text = plan.read_text(encoding="utf-8")
    start = plan_text.index("## 結果紀錄")
    plan.write_text(
        plan_text[:start] + "## 結果紀錄\n\n" + "\n".join(report[report.index("## 與層級一比較（非空案例）") :]) + "\n",
        encoding="utf-8",
    )
    todo = ROOT / "docs/TODO.md"
    todo.write_text(
        todo.read_text(encoding="utf-8").replace(
            "| 06 | 11/13～11/19 | 第三階段層級二 | [開啟](todo/week06.md) | ⬜ 未開始 |",
            "| 06 | 11/13～11/19 | 第三階段層級二 | [開啟](todo/week06.md) | ✅ 已完成 |",
        ),
        encoding="utf-8",
    )
    print(json.dumps({"v1": summaries["v1"], "review": review_counts["v1"], "output": str(output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
