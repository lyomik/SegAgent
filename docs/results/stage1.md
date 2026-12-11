# 第一階段成績

現役比較是 nnU-Net、SegResNet、UNet++、Attention U-Net、V-Net。訓練配方見 [第一階段計畫](../Stage1/Stage1_plan.md)。排名只看下面這一輪。2026-12-04 以前的候選、舊配方與全體積數字在 [封存](../archive/stage1_before_20261204.md)，不進入這次排名。

## 這一輪：`val_select` 結節中心 64³

2026-12-05 的共用配方。佇列 `experiments/stage1/training_queue/20261205-nodule-recipe-v2` 依序訓練 nnU-Net、SegResNet、UNet++、Attention U-Net、V-Net。2026-12-09 起 PVTFormer 退出這一輪，改由文獻表上的 V-Net 接在四個三維模型之後；五個都吃整塊 64³。2026-12-11 以各 run 的 `best.pt` 評這 94 個結節。逐結節 CSV 在 `experiments/stage1/evaluation/20261211-nodule-recipe-val-select/`。

排名集合是 `val_select`：50 例、94 個結節。每個結節以實例遮罩質心為中心切 64³，越界補 0。立方裡的目標只含該結節。五個模型都整塊送入。Dice、F1、AUC、HD95、ASD 先對結節計算再平均。± 是樣本標準差；HD95 與 ASD 的單位是 mm。預測為空時該結節 Dice 與 F1 為 0，表面距離為無限。表中的 HD95 與 ASD 只平均有限值，括號是無限的結節數。有無限值時，表面門檻未過。

F1 是二元體素精確率與召回率的調和平均，與 Dice 使用同一組真陽、假陽、假陰，所以逐結節 F1 等於 Dice，平均與標準差也相同。AUC 是立方內前景 softmax 機率對該結節實例遮罩的 ROC AUC；94 個立方都同時有前景與背景，沒有未定義的 AUC。合格線仍是 Dice、HD95、ASD，F1 與 AUC 不改排名。

合格線是 Dice ≥ 0.824、HD95 ≤ 4.21 mm、ASD ≤ 1.42 mm。未過線不進入排名。Dice 差距小於 0.010 時改看 HD95，再看 ASD。

| 模型            | Checkpoint                                     | 結節數 |            Dice ↑ |              F1 ↑ |             AUC ↑ |    HD95 mm ↓ |     ASD mm ↓ | 等級       |
| --------------- | ---------------------------------------------- | -----: | ----------------: | ----------------: | ----------------: | ------------: | ------------: | ---------- |
| nnU-Net         | `20261205-nnunet-nodule-recipe-seed42`         |     94 | 0.8468 ± 0.0571 | 0.8468 ± 0.0571 | 0.9937 ± 0.0158 | 1.31 ± 1.13 | 0.42 ± 0.20 | 合格       |
| SegResNet       | `20261205-segresnet-nodule-recipe-seed42`      |     94 | 0.8359 ± 0.0655 | 0.8359 ± 0.0655 | 0.9927 ± 0.0169 | 1.30 ± 0.75 | 0.46 ± 0.25 | 合格       |
| UNet++          | `20261205-unetpp-nodule-recipe-seed42`         |     94 | 0.8494 ± 0.0595 | 0.8494 ± 0.0595 | 0.9950 ± 0.0138 | 1.30 ± 0.75 | 0.42 ± 0.21 | 公開強基準 |
| Attention U-Net | `20261205-attention-unet-nodule-recipe-seed42` |     94 | 0.8452 ± 0.0655 | 0.8452 ± 0.0655 | 0.9989 ± 0.0029 | 1.18 ± 0.41 | 0.41 ± 0.18 | 合格       |
| V-Net           | `20261205-vnet-nodule-recipe-seed42`           |     94 | 0.8247 ± 0.0897 | 0.8247 ± 0.0897 | 0.9949 ± 0.0102 | 1.38 ± 0.95 | 0.48 ± 0.27 | 合格       |

五個預測都非空，表面距離都有限，都過合格線。UNet++ 的 Dice、HD95、ASD 同時達到公開強基準。排名是 Attention U-Net、UNet++、nnU-Net、SegResNet、V-Net。UNet++ 0.8494、nnU-Net 0.8468、Attention U-Net 0.8452 的 Dice 差距小於 0.010，HD95 分別是 1.30、1.31、1.18 mm，所以 Attention U-Net 排第一，UNet++ 排在 nnU-Net 之前。nnU-Net 與 SegResNet 的 Dice 差 0.0109，SegResNet 排第四。V-Net 的 Dice 是 0.8247，排第五。
