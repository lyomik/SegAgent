# 封存：2026-12-11 的 UNet++ 注意力輪次

同日稍早曾把 `val_select` Dice 最高的 UNet++ 當成第二階段骨幹。排名改看 HD95 之後，骨幹換成 Attention U-Net。這份不進入現役比較。現役成績在 [第二階段成績](../results/stage2.md)，現役接法在 [五種注意力模組](../Stage2/Attention_Modules.md)。

## 2026-12-11 同日的 UNet++

同日 15:48 起，曾把 `val_select` Dice 最高的 UNet++ 當成骨幹開跑。基準是 `20261205-unetpp-nodule-recipe-seed42` 的 `best.pt`（epoch 103）。run id 是 `20261211-unetpp-{se,cbam,eca,ca,mhsa}-nodule-recipe-seed42`，佇列 `experiments/stage2/training_queue/20261211-unetpp-nodule-recipe-v1`。注意力接在五個編碼級輸出上，通道 32、32、64、128、256，對應 64³、32³、16³、8³、4³。評分協議與現役第一階段相同：`val_select` 的 94 個結節、實例遮罩、結節中心 64³。這張表不進入 Attention U-Net 的比較。

這張表只收各 run `best.pt` 的結節評分。基準列來自 2026-12-11 已完成的評分，逐結節 CSV 在 `experiments/stage1/evaluation/20261211-nodule-recipe-val-select/unetpp/`。五個注意力要等各自的 `best.pt` 用同一套立方計分後才填數字。

佇列於 2026-12-11 15:48 啟動，SE 先跑，CBAM、ECA、CA、MHSA 排在後面。16:02 的現役文件曾寫到 epoch 9；那個時刻之後日誌仍在增加，封存不把某個 epoch 當成收尾。即時進度看 `experiments/stage2/training_queue/20261211-unetpp-nodule-recipe-v1/logs/se.log`。這輪不進入 Attention U-Net 的比較，下表注意力列維持當時的待評狀態。

| 配置       | Checkpoint                                 | 結節數 |            Dice ↑ |              F1 ↑ |             AUC ↑ |    HD95 mm ↓ |     ASD mm ↓ | 等級       |
| ---------- | ------------------------------------------ | -----: | ----------------: | ----------------: | ----------------: | ------------: | ------------: | ---------- |
| 基準 UNet++ | `20261205-unetpp-nodule-recipe-seed42`    |     94 | 0.8494 ± 0.0595 | 0.8494 ± 0.0595 | 0.9950 ± 0.0138 | 1.30 ± 0.75 | 0.42 ± 0.21 | 公開強基準 |
| + SE       | `20261211-unetpp-se-nodule-recipe-seed42`  |      — |                 — |                 — |                 — |            — |            — | 訓練中     |
| + CBAM     | `20261211-unetpp-cbam-nodule-recipe-seed42` |     — |                 — |                 — |                 — |            — |            — | 排隊       |
| + ECA      | `20261211-unetpp-eca-nodule-recipe-seed42` |      — |                 — |                 — |                 — |            — |            — | 排隊       |
| + CA       | `20261211-unetpp-ca-nodule-recipe-seed42`  |      — |                 — |                 — |                 — |            — |            — | 排隊       |
| + MHSA     | `20261211-unetpp-mhsa-nodule-recipe-seed42` |     — |                 — |                 — |                 — |            — |            — | 排隊       |

基準的 94 個預測都非空，表面距離都有限。Dice、HD95、ASD 同時達到公開強基準。

## 同日的 UNet++ 接法

2026-12-11 同日稍早，曾把 `val_select` Dice 最高的 UNet++ 當成骨幹。SE、CBAM、ECA、CA、MHSA 接在五個編碼級輸出上，通道 32、32、64、128、256，對應 64³、32³、16³、8³、4³。編碼器往下一級仍吃未加模組的特徵；巢狀解碼器的跳躍與瓶頸讀加過模組的特徵。解碼器自己產生的節點不再加模組。程式由 `src/segagent/models/unetpp/adapter.py` 接上。那一輪的權重不套到 Attention U-Net。

