# 第二階段成績

2026-12-11 起，這一輪的固定骨幹是第一階段排名第一的 Attention U-Net。比較只看下面這一輪。同日的 UNet++、2026-12-08 的 SegResNet，以及更早的 SegFormer 都在文末的封存連結，不進入這次比較。實驗設計見 [第二階段計畫](../Stage2/Stage2_plan.md)。

## 這一輪：Attention U-Net，`val_select` 結節中心 64³

基準是 `20261205-attention-unet-nodule-recipe-seed42` 的 `best.pt`（epoch 191）。五個外加模組用同一套結節中心 64³ 配方從頭訓練，這次還沒有開跑。接法見 [五種注意力模組](../Stage2/Attention_Modules.md)：通道 16、32、64、128、256，對應 64³、32³、16³、8³、4³。下採樣讀編碼特徵本身；Oktay 閘的跳躍讀加過模組的特徵；4³×256 的模組接在轉置卷積之前。

排名集合與 [第一階段成績](stage1.md) 相同：`val_select` 的 50 例、94 個結節。每個結節以實例遮罩質心為中心切 64³，越界補 0，立方裡的目標只含該結節。Dice、F1、AUC、HD95、ASD 先對結節計算再平均。± 是樣本標準差；HD95 與 ASD 的單位是 mm。預測為空時該結節 Dice 與 F1 為 0，表面距離為無限。合格線是 Dice ≥ 0.824、HD95 ≤ 4.21 mm、ASD ≤ 1.42 mm。F1 與 Dice 使用同一組真陽、假陽、假陰，所以逐結節 F1 等於 Dice。

這張表先收基準。五個外加模組要等各自的 `best.pt` 用同一套立方計分後才補列。基準列來自 2026-12-11 已完成的評分，逐結節 CSV 在 `experiments/stage1/evaluation/20261211-nodule-recipe-val-select/attention_unet/`。

| 配置                 | Checkpoint                                     | 結節數 |            Dice ↑ |              F1 ↑ |             AUC ↑ |    HD95 mm ↓ |     ASD mm ↓ | 等級 |
| -------------------- | ---------------------------------------------- | -----: | ----------------: | ----------------: | ----------------: | ------------: | ------------: | ---- |
| 基準 Attention U-Net | `20261205-attention-unet-nodule-recipe-seed42` |     94 | 0.8452 ± 0.0655 | 0.8452 ± 0.0655 | 0.9989 ± 0.0029 | 1.18 ± 0.41 | 0.41 ± 0.18 | 合格 |

基準的 94 個預測都非空，表面距離都有限。


## 已封存的輪次

這些輪次不進入上面的比較。

- [2026-12-11 的 UNet++](../archive/stage2_unetpp_20261211.md)：同日 15:48 把 Dice 最高的 UNet++ 當骨幹。佇列若仍在跑，也不改這一輪。
- [2026-12-08 的 SegResNet](../archive/segresnet_nodule_20261208.md)：舊配方權重的單結節協議。`scripts/run_segresnet_stage23.py` 寫回該檔。
- [SegFormer](../archive/stage2_segformer.md)：2026-11-14 與 2026-11-01。`scripts/summarize_stage2.py` 與 `scripts/summarize_stage2_replications.py` 寫回該檔。
