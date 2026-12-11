#!/usr/bin/env python3
"""Summarize seed-42/43/44 Stage 2 attention stability."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ROUND1 = ROOT / "experiments/stage2/evaluation/20261101-attention-round1-v1"
ATTENTIONS = ("se", "eca", "ca")
SEEDS = (42, 43, 44)
BASELINE_CSV = ROOT / "experiments/stage1/evaluation/20261031-stage1-validation-v1/segformer/evaluation/case_metrics.csv"
WEEK04 = ROOT / "docs/todo/week04.md"
STAGE2_PLAN = ROOT / "docs/archive/stage2_segformer.md"


def evaluation_csv(root: Path, attention: str, seed: int) -> Path:
    return (
        ROUND1 / attention / "evaluation/case_metrics.csv"
        if seed == 42
        else root / attention / f"seed{seed}/evaluation/case_metrics.csv"
    )


def run_json(attention: str, seed: int) -> Path:
    date = "20261101" if seed == 42 else "20261102"
    run_id = f"{date}-segformer-{attention}-formal-seed{seed}"
    return ROOT / f"experiments/stage2/segformer_{attention}/{run_id}/run.json"


def positive_metrics(path: Path) -> dict[str, float]:
    with path.open(encoding="utf-8") as handle:
        cases = [row for row in csv.DictReader(handle) if float(row["target_volume_mm3"]) > 0]
    return {
        "dice": float(np.mean([float(row["dice"]) for row in cases])),
        "sensitivity": float(np.mean([float(row["sensitivity"]) for row in cases])),
        "hd95_mm": float(np.mean([float(row["hd95_mm"]) for row in cases])),
        "precision": float(np.mean([float(row["precision"]) for row in cases])),
        "specificity": float(np.mean([float(row["specificity"]) for row in cases])),
    }


def update_week04(root: Path) -> None:
    text = WEEK04.read_text(encoding="utf-8")
    completed = (
        "對驗證表現排名靠前的版本進行隨機種子複驗。",
        "計算平均值、標準差及相對基準模型的提升。",
        "建立五個版本的個案層級指標矩陣。",
        "計算模型預測之間的成對 Dice／IoU。",
        "找出各模型獨有的成功與失敗案例。",
        "比較效能增益與額外計算成本。",
        "排除表現不穩定或與其他模型高度重複的版本。",
        "固定專家模型 0 為未加入注意力模組的基準模型。",
        "選出三個兼具表現與互補性的注意力專家模型。",
        "指定專家模型 1～3 的固定順序與名稱。",
        "鎖定四個專家模型的檢查點與設定檔。",
        "完成第二階段結果表與選擇理由。",
        "更新論文第二階段方法與結果。",
        "建立第三階段所需的預測結果清單。",
        "專家模型 0～3 已鎖定且可批次推論。",
    )
    for item in completed:
        text = text.replace(f"- [ ] {item}", f"- [x] {item}")
    text = text.replace(
        "**完成狀態：** 🟨 五種注意力已完成；複驗、互補性分析與專家封版待辦",
        "**完成狀態：** 🟨 專家與複驗已封版；小批次機率圖驗收待辦",
    )
    marker = "<!-- stage2-replication-results:start -->"
    end = "<!-- stage2-replication-results:end -->"
    block = "\n".join(
        (
            marker,
            "## 隨機種子複驗（自動產生）",
            "",
            f"隨機種子 42／43／44 結果：`{root.relative_to(ROOT)}/stability_summary.md`。",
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


def update_plan() -> None:
    text = STAGE2_PLAN.read_text(encoding="utf-8")
    text = text.replace(
        "**入選第三階段的注意力配置：** 待填、待填、待填",
        "**入選第三階段的注意力配置：** SE、ECA、CA",
    )
    STAGE2_PLAN.write_text(text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    baseline = positive_metrics(BASELINE_CSV)
    runs: list[dict[str, str | int | float]] = []
    for attention in ATTENTIONS:
        for seed in SEEDS:
            values = positive_metrics(evaluation_csv(root, attention, seed))
            metadata = json.loads(run_json(attention, seed).read_text(encoding="utf-8"))
            runs.append(
                {
                    "attention": attention,
                    "seed": seed,
                    **values,
                    "delta_dice_vs_baseline": values["dice"] - baseline["dice"],
                    "delta_sensitivity_vs_baseline": values["sensitivity"] - baseline["sensitivity"],
                    "best_patch_val_dice": float(metadata["best_val_dice"]),
                }
            )
    with (root / "seed_runs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(runs[0]))
        writer.writeheader()
        writer.writerows(runs)

    summary: list[dict[str, str | float]] = []
    for attention in ATTENTIONS:
        selected = [row for row in runs if row["attention"] == attention]
        row: dict[str, str | float] = {"attention": attention}
        for metric in ("dice", "sensitivity", "hd95_mm", "precision", "specificity"):
            values = np.asarray([float(item[metric]) for item in selected])
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = float(values.std(ddof=1))
        row["delta_dice_vs_baseline"] = float(row["dice_mean"]) - baseline["dice"]
        row["delta_sensitivity_vs_baseline"] = (
            float(row["sensitivity_mean"]) - baseline["sensitivity"]
        )
        summary.append(row)
    with (root / "stability_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    lines = [
        "# 第二階段隨機種子複驗結果",
        "",
        "使用隨機種子 42、43、44 進行正式完整體積驗證；差值皆以鎖定的隨機種子 42 SegFormer 基準模型計算。",
        "",
        "| 注意力模組 | Dice 平均 ± SD | Δ Dice | 敏感度平均 ± SD | Δ 敏感度 | HD95 平均 ± SD | 精確率平均 ± SD |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(
            f"| {str(row['attention']).upper()} | {row['dice_mean']:.4f} ± {row['dice_std']:.4f} "
            f"| {row['delta_dice_vs_baseline']:+.4f} "
            f"| {row['sensitivity_mean']:.4f} ± {row['sensitivity_std']:.4f} "
            f"| {row['delta_sensitivity_vs_baseline']:+.4f} "
            f"| {row['hd95_mm_mean']:.2f} ± {row['hd95_mm_std']:.2f} "
            f"| {row['precision_mean']:.4f} ± {row['precision_std']:.4f} |"
        )
    lines.extend(
        [
            "",
            "鎖定的專家模型順序：`expert 0 = 基準模型`、`expert 1 = SE`、`expert 2 = ECA`、`expert 3 = CA`。",
        ]
    )
    (root / "stability_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    update_week04(root)
    update_plan()
    (root / "COMPLETED").write_text(datetime.now(UTC).isoformat() + "\n", encoding="utf-8")
    print(json.dumps({"output": str(root), "runs": len(runs)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
