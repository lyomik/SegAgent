# 第一階段各模型訓練配方

日期：2026-11-11。硬體：單張 NVIDIA GeForce RTX 5080（16 GB）。

資料切分、標註、共用前處理與最後的全體積評估固定。下面只改各模型自己的優化器、學習率、週期、批次、分塊與損失。訓練中的 checkpoint 仍用正樣本 patch Dice 挑選，因為每個 epoch 做完整 133 例全體積驗證會把五個模型的佇列拉長數倍；正式排名改以全體積推論為準。

舊的共用配方是 AdamW、學習率 1e-4、100 epochs、每 epoch 128 步、batch 1、只有翻轉。那組設定留在 `configs/experiments/stage1/baseline_training.yaml`，各模型 YAML 的 `training` 會覆寫它。

## 對照

| 模型 | 優化器 | 學習率排程 | Epochs × steps | Batch | 分塊 | 損失 |
| --- | --- | --- | --- | ---: | --- | --- |
| nnU-Net v2 | SGD，動量 0.99，weight decay 3e-5 | poly，指數 0.9，初始學習率 0.01 | 1000 × 250 | 2 | 128³ | nnU-Net 的 Dice+CE 與深度監督 |
| SegResNet | AdamW，weight decay 1e-5 | cosine，無暖身，初始學習率 1e-4 | 250 × 200 | 2 | 64³ | CE+Dice |
| SegFormer MiT-B0 | AdamW，weight decay 0.01 | poly，指數 1.0，初始學習率 6e-5 | 160 × 250 | 16 | 256² | CE+Dice |
| Swin-UNETR | AdamW，weight decay 1e-5 | cosine，前 10 個 epoch 暖身，初始學習率 1e-4 | 250 × 200 | 1，累積 2 步，有效 batch 2 | 128³ | CE+Dice |
| PVTFormer | Adam，weight decay 0 | poly，指數 0.9，初始學習率 1e-4 | 250 × 160 | 8，累積 2 步，有效 batch 16 | 256² | CE+Dice |

正樣本 patch 機率維持 0.8，資料增強維持隨機翻轉。種子是 42。

## 各模型為什麼這樣設

### nnU-Net v2

使用官方預設 `nnUNetTrainer`，不再用只跑 100 epochs 的 `nnUNetTrainer_100epochs`。這組資料已經規劃完成：`3d_fullres`、分塊 128×128×128、batch 2、間距 1 mm。優化器、增強、深度監督與 1000 epochs 都由 nnU-Net 自己決定。

送進 nnU-Net 的影像仍是共用前處理後的 NIfTI。nnU-Net 在自己的流程裡會再做 CT 正規化；plans 裡的間距已是 1 mm，與共用前處理的目標間距一致。

### SegResNet

沿用 MONAI SegResNet 的殘差編碼與相加跳躍，起始通道 32，四級編碼塊數 1、2、2、4。沒有 VAE，也沒有深度監督。輸入是文獻表的 64³。AdamW、學習率 1e-4、weight decay 1e-5、cosine 排程，沒有暖身。batch 2 直接放入，不累積梯度。250 epochs、每 epoch 200 步，與其他單卡三維模型的長度相同。

MedNeXt-S 的舊配方（AdamW、學習率 1e-3、128³、深度監督、batch 1 再累積 2 步）留在 `configs/models/mednext.yaml`，不再訓練。

### SegFormer MiT-B0

SegFormer 在 ADE20K 使用 AdamW、學習率 6e-5、weight decay 0.01、poly 排程。編碼器維持 ImageNet 預訓練。論文損失是交叉熵；肺結節體素很少，這裡改成 CE 與 Dice 各 0.5，避免預測整片背景。256²、batch 16 在這張卡上約 1.2 GB。

### Swin-UNETR

沿用 MONAI 對 Swin-UNETR 的 AdamW、學習率 1e-4、weight decay 1e-5，以及 cosine 與暖身。編碼器載入既有的 3D CT 自監督權重。分塊從 64³ 提高到 128³（約 6.6 GB），讓感受野接近 nnU-Net 的規劃。batch 2 不再往上加，改以梯度累積湊有效 batch 2。

### PVTFormer

論文使用 Adam、學習率 1e-4、batch 16、BCE+Dice，輸入 256²，編碼器是 ImageNet 的 PVT v2 B3。兩類 logits 下的 CE+Dice 對應這個 BCE+Dice。batch 8 約 4.4 GB，再累積 2 步，有效 batch 是論文的 16。論文寫 500 epochs；這次先跑 250 epochs，讓它和其他四個模型排在同一條單卡佇列裡。

## 這次執行

2026-11-14 的 SegFormer 主線與 2026-11-17 的 PVTFormer 全體積評估已完成。分數見 [第一階段成績](../results/stage1.md)。

nnU-Net 用官方 `nnUNetTrainer`（1000 epochs、`3d_fullres`、128³、batch 2）。2026-10-31 的 `nnUNetTrainer_100epochs` 留在原目錄，不覆寫。PVTFormer 用上面的配方：PVT v2 B3、250 epochs、每 epoch 160 steps、batch 8 再累積 2 步。論文的 500 epochs 這次不跑。

2026-11-16 21:58，nnU-Net 在 epoch 51 被 CUDA context 中斷（`CUDA_ERROR_UNKNOWN`，行程結束碼 -6），`checkpoint_latest.pth` 停在 epoch 50。續跑時資料增強程序數改為 4，每 5 個 epoch 覆寫 checkpoint，CUDA 中斷後最多再試 30 次。2026-11-18 的排程接上這個 checkpoint，並於 2026-11-19 02:36 跑完 1000 epochs。Swin-UNETR 新配方於 2026-11-20 22:47 跑完 250 epochs。這兩次都還沒有本專案的全體積評估。

SegResNet 使用上面的配方，run id 是 `20261123-segresnet-recipe-seed42`。啟動時間是 2026-11-23 05:52（UTC+8），腳本是 `scripts/launch_segresnet_20261123.sh`。MedNeXt 不再訓練。

```bash
python scripts/run_nnunet_pvtformer.py
```

紀錄在 `experiments/stage1/training_queue/20261116-nnunet-pvtformer-v1/`。SegFormer 主線的紀錄仍在 `experiments/stage1/training_queue/20261114-segformer-primary-v1/`。數字彙總見 [第一階段成績](../results/stage1.md)。
