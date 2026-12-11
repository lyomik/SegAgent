# 封存：2026-12-08 的 SegResNet 結節輪次

這輪用舊配方的 SegResNet（epoch 173）先做單結節協議，不等五個骨幹重跑完。注意力沒有跑完，層級一與層級二只有 expert 0。2026-12-11 起第二階段骨幹是 Attention U-Net，這份不沿用。

`scripts/run_segresnet_stage23.py` 若重跑，三個標記區塊寫回本檔，不寫現役成績。

## 接法

SegResNet 把同一五個模組接在四個編碼級輸出上，解碼器仍用原來的上採樣與相加。通道是 32、64、128、256，對應 64³、32³、16³、8³，由 `src/segagent/models/segresnet/adapter.py` 接到 `encode` 與 `decode` 之間。那一輪的權重不套到 Attention U-Net。


## 2026-12-08 的 SegResNet

當時的基準是 `20261123-segresnet-recipe-seed42/best.pt`（epoch 173）。成績用 [評測表](../Stage1/Evaluation.md) 的單結節協議：176 個驗證結節、立方只含該結節的實例遮罩、影像維持這顆權重訓練時的 0～1。

<!-- segresnet-nodule-stage2:start -->

## SegResNet 單結節協議

立方以該結節實例質心為中心，64³，越界補 0。目標是 `instances == nodule_id`，同一立方裡的其他結節是背景。預測是前景 softmax > 0.5。Dice、HD95、ASD 先對結節計算再平均，± 是樣本標準差（ddof=1）。HD95 與 ASD 的單位是 mm；這次 176 顆的表面距離都有限。

這顆權重在 0～1 影像上訓練，評分不再做 z-score。Gu 等人的模型在進網路前做零均值單位方差，而且 ± 是五折之間的標準差；下表是種子 42 的單一切分。合格線是 Dice ≥ 0.824、HD95 ≤ 4.21 mm、ASD ≤ 1.42 mm，三條同時達到才算過。

176 顆裡有 27 顆的 64³ 還含別的結節，那些多出來的前景平均 578 體素、最多 3765 體素。2026-12-04 的 0.8230 ± 0.0992 把這些體素算進目標，所以不拿來對合格線。

| 配置                 | 結節數 |          Dice ↑ |   Sensitivity ↑ |    HD95 mm ↓ |    ASD mm ↓ | Precision ↑ | Specificity ↑ | 等級       |
| -------------------- | -----: | ---------------: | ---------------: | ------------: | -----------: | -----------: | -------------: | ---------- |
| 基準 SegResNet       |    176 | 0.8007 ± 0.1433 | 0.8502 ± 0.0915 |  4.81 ± 8.90 | 1.57 ± 3.52 |       0.7925 |         0.9992 | 未達合格   |
| 基準，`val_select` |     94 | 0.7902 ± 0.1424 | 0.8432 ± 0.1081 | 5.79 ± 10.35 | 1.86 ± 4.06 |       0.7812 |         0.9992 | 未達合格   |
| 基準，`val_meta`   |     82 | 0.8127 ± 0.1442 | 0.8581 ± 0.0675 |  3.68 ± 6.76 | 1.23 ± 2.76 |       0.8054 |         0.9992 | 不參與排名 |

對照同一協議的公開點估計：3D U-Net 0.824 / 4.21 / 1.42，表內 SegResNet 0.843 / 3.71 / 1.26，nnU-Net 0.849 / 3.62 / 1.28，ShapeField-Nodule 0.873 / 2.95 / 1.03。這顆權重三條線都沒過：Dice 0.8007、HD95 4.81 mm、ASD 1.57 mm。

注意力沒有跑完。`20261208-segresnet-se-recipe-seed42` 用 `scripts/train.py`（AdamW、cosine、250 epochs），日誌停在 epoch 42，程序已不在，`run.json` 仍寫 `running`。CBAM、ECA、CA、MHSA 沒有開跑。上表因此只有基準三列。逐結節 CSV：`experiments/stage1/evaluation/20261208-segresnet-instance-protocol/segresnet/nodule_metrics.csv`。

<!-- segresnet-nodule-stage2:end -->


<!-- segresnet-nodule-level1:start -->
## SegResNet 單結節協議

expert 0 是 `20261123-segresnet-recipe-seed42/best.pt`。計分與第二階段相同：176 個驗證結節、只含該結節的實例遮罩、影像維持 0～1。融合權重以後只在 `val_meta` 的 82 顆上擬合。SE、CBAM、ECA、CA、MHSA 的 checkpoint 還沒齊，硬投票、機率平均與加權平均這次不算。

| 方法 | 結節數 | Dice ↑ | Sensitivity ↑ | HD95 mm ↓ | ASD mm ↓ | 等級 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| expert 0 基準 | 176 | 0.8007 ± 0.1433 | 0.8502 ± 0.0915 | 4.81 ± 8.90 | 1.57 ± 3.52 | 未達合格 |

這個 0.8007 低於同協議合格線 0.824，也低於 Gu 等人表內的 SegResNet 0.843。2026-12-04 的 0.8230 用的是立方內語意聯集，不拿來當 expert 0。
<!-- segresnet-nodule-level1:end -->

<!-- segresnet-nodule-level2:start -->
## SegResNet 單結節協議

規則要等四個專家的機率圖。目前只有 expert 0，單結節協議下 176 顆 Dice 0.8007 ± 0.1433、HD95 4.81 ± 8.90 mm、ASD 1.57 ± 3.52 mm，未達合格線。閾值仍只會用 `val_meta` 擬合；v1 若不高於層級一，就不把規則寫進主線。注意力 checkpoint 齊了才跑這一節。
<!-- segresnet-nodule-level2:end -->
