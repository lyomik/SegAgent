# 第一階段成績

排名用 [公開平測協議](../Stage1/Evaluation.md) 的結節中心 64³。全體積滑動視窗另記在後面，只供內部對照，不與協議的文獻表比較。實驗設計見 [第一階段計畫](../Stage1/Stage1_plan.md)。

## 公開平測協議成績

更新日期：2026-12-02。驗證集 176 個結節，來自 133 例中的 90 例有結節案例。每個結節以實例遮罩質心為中心切 64³，越界補 0。三維模型整塊送入；二維模型逐張軸向 64×64 再堆回。標註是立方內的 50% 共識遮罩。nnU-Net 另套用 plans 的 CTNormalization。

Dice、HD95、ASD 先對結節計算再平均。± 是樣本標準差，單位 mm。預測為空時該結節 Dice 為 0，表面距離為無限。表中的 HD95 與 ASD 只平均有限值，括號是無限的結節數。有無限值時，表面門檻未過。

逐結節 CSV 在 `experiments/stage1/evaluation/20261202-nodule-protocol-v1/`。

| 模型 | Checkpoint | 結節數 | Dice ↑ | HD95 mm ↓ | ASD mm ↓ | 等級 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| nnU-Net v2 | `nnUNetTrainer` fold 0 `checkpoint_final.pth`（epoch 1000） | 176 | 0.0000 ± 0.0000 | —（∞ 176） | —（∞ 176） | 未達合格 |
| SegResNet | `20261123-segresnet-recipe-seed42/best.pt`（epoch 173） | 176 | 0.8230 ± 0.0992 | 4.35 ± 8.59 | 1.18 ± 2.55 | 未達合格 |
| SegFormer | `20261111-segformer-recipe-seed42/best.pt`（epoch 98） | 176 | 0.1782 ± 0.2778 | 10.19 ± 11.39（∞ 109） | 3.87 ± 4.83（∞ 109） | 未達合格 |
| Swin-UNETR | `20261119-swin_unetr-recipe-seed42/best.pt`（epoch 129） | 176 | 0.3905 ± 0.3776 | 7.85 ± 11.33（∞ 70） | 3.06 ± 6.06（∞ 70） | 未達合格 |
| PVTFormer | `20261116-pvtformer-recipe-seed42/best.pt`（epoch 98） | 176 | 0.6537 ± 0.2499 | 7.91 ± 11.32（∞ 14） | 2.35 ± 3.87（∞ 14） | 未達合格 |

合格線是 Dice ≥ 0.824、HD95 ≤ 4.21 mm、ASD ≤ 1.42 mm，三條同時達到才過線。這五個 checkpoint 都未過線，因此不進入第一階段排名。

協議 Dice 最高的是 SegResNet，0.8230。ASD 1.18 mm 已低於 1.42 mm。Dice 距合格線 0.001，HD95 4.35 mm 高於 4.21 mm。這個 best 在 epoch 173；訓練於 epoch 204 暫停，配方長度是 250 epochs。

nnU-Net v2 的 0.0000 與它自己的全體積驗證相同。`fold_0/validation/summary.json` 在 133 例上的前景 Dice 是 0，TP 與 FP 都是 0。結節中心 128³ 上，全解析度前景 logit 約 -18，argmax 沒有前景體素。五個深度監督頭裡，只有最粗的 8³ 頭有前景；推論用的全解析度頭沒有。1000 個 epoch 的 hard Dice 都是 0，loss 仍降到約 -0.3，`checkpoint_best.pth` 因此停在 epoch 0。表內用的是 epoch 1000 的 `checkpoint_final.pth`。

SegFormer 的全體積預測若只裁到結節中心 64³，Dice 是 0.538。上表把 64×64 軸向切面送進模型，Dice 是 0.1782。二維模型的訓練分塊是 256²。

## 全體積滑動視窗

更新日期：2026-11-22。Dice 與 Sensitivity 是 90 個非空案例的平均 ± 標準差。HD95 只平均有限值，單位是 mm。Precision 與 Specificity 是全部 133 例。只有新配方且已做全體積評估的模型可以互相比較。

| 模型 | Dice ↑ | Sensitivity ↑ | HD95 ↓ | Precision ↑ | Specificity ↑ | 備註 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| nnU-Net v2 | 0.0042 ± 0.0169 | 0.0022 ± 0.0090 | 97.00 ± 73.08 | 0.1866 | 1.0000 | 舊配方 100 epochs 的全體積數字。新配方 1000 epochs 已於 2026-11-19 02:36 訓練完成，尚無本專案全體積評估 |
| SegResNet | — | — | — | — | — | 正式配方在 epoch 204 暫停，best 在 epoch 173。尚無全體積評估 |
| SegFormer | 0.2752 ± 0.2182 | 0.5027 ± 0.2646 | 174.16 ± 52.42 | 0.1576 | 0.9999 | 新配方 160 epochs，已完成。參數量 3,714,658 |
| Swin-UNETR | 0.0480 ± 0.1056 | 0.1233 ± 0.2147 | 225.48 ± 49.65 | 0.0235 | 0.9997 | 舊配方全體積數字。新配方 250 epochs 已於 2026-11-20 22:47 完成，尚無全體積評估 |
| PVTFormer | 0.1545 ± 0.1569 | 0.7564 ± 0.1634 | 183.24 ± 46.71 | 0.0671 | 0.9997 | 新配方 250 epochs，已完成。PVT v2 B3，參數量 45,512,770 |

出處：`experiments/stage1/evaluation/20261031-stage1-validation-v1/stage1_results.md`。SegFormer 的新分數在 `experiments/stage1/evaluation/20261114-segformer-primary-v1/segformer/`，PVTFormer 在 `experiments/stage1/evaluation/20261116-nnunet-pvtformer-v1/pvtformer/`。

**目前領先的全體積模型：** SegFormer MiT-B0（非空 Dice 0.2752）。PVTFormer 的 Sensitivity 較高（0.7564），Dice 較低。nnU-Net v2 與 Swin-UNETR 的新配方已訓練完成，還沒有全體積成績。SegResNet 停在 epoch 204。第一階段尚未封版。

MedNeXt 已於 2026-11-22 退出現役清單。它的舊配方全體積非空 Dice 是 0.0521 ± 0.1257，不再進入排名。
