# 基準模型管理

現役比較以 [第一階段計畫](Stage1/Stage1_plan.md) 的五個模型為準。各模型的 YAML 負責架構與初始化；資料集建構和共用前處理統一放在 `configs/dataset/lung_nodule.yaml`。

## 現役模型

| 固定代號 | 執行後端 | 輸入 | 初始化 | 程式 |
| --- | --- | --- | --- | --- |
| `nnunet` | 專案內的 PlainConvUNet。這一輪不用官方 `nnUNetTrainer` | 64³ | 從頭 | 已有轉接器。共用配方由 `scripts/train_nodule_recipe.py` 在行程內建構 |
| `segresnet` | MONAI SegResNet | 64³ | 從頭 | 已有 |
| `unetpp` | MONAI `BasicUNetPlusPlus` | 64³ | 從頭 | 已有 |
| `attention_unet` | MONAI `AttentionUnet` | 64³ | 從頭 | 已有 |
| `vnet` | MONAI `VNet` | 64³ | 從頭 | 2026-12-09 建入。PReLU，卷積核 5，dropout 關掉 |

五個模型都接收單通道 CT、整塊 64³，並輸出背景與結節兩個類別的 logits。

`configs/models/baselines.yaml` 註冊現役的 `nnunet`、`segresnet`、`unetpp`、`attention_unet`、`vnet`，並保留已退出的 `segformer`、`swin_unetr`、`pvtformer`。這三個退出項的 `enabled` 仍是 true，`scripts/smoke_test_models.py` 會一併載入。現役比較以 [第一階段計畫](Stage1/Stage1_plan.md) 的五個模型為準。

## 已退出、設定檔仍留著

| 固定代號 | 退出日期 | 設定檔 |
| --- | --- | --- |
| `unetr` | 2026-11-11 | `configs/models/unetr.yaml` |
| `mednext` | 2026-11-22 | `configs/models/mednext.yaml` |
| `segformer` | 2026-12-04 | `configs/models/segformer.yaml` |
| `swin_unetr` | 2026-12-04 | `configs/models/swin_unetr.yaml` |
| `pvtformer` | 2026-12-09 | `configs/models/pvtformer.yaml` |

## 設定歸屬

- `configs/models/baselines.yaml`：程式目前載入的註冊表。現役五個模型以 [第一階段計畫](Stage1/Stage1_plan.md) 為準。
- `configs/models/<name>.yaml`：執行後端、架構、初始化與檢查點政策。
- `configs/dataset/lung_nodule.yaml`：標準資料集建構與所有共用前處理。
- `experiments/stage1/<model>/<run_id>/`：鎖定的設定快照、日誌、指標與預測。
- `checkpoints/stage1/<model>/<run_id>/`：訓練產生的檢查點。
- `checkpoints/pretrained/<model>/`：唯讀的上游初始化權重。

不得覆寫實驗目錄，也不得以不同設定重複使用同一個 `run_id`。一般實驗只保留
`best` 和 `last` 檢查點；鎖定供正式比較的檢查點時，必須記錄 SHA-256 摘要。

## 管理命令

```bash
python scripts/manage_models.py list
python scripts/manage_models.py validate
python scripts/manage_models.py validate --runtime
python scripts/manage_models.py validate --strict
python scripts/smoke_test_models.py
python scripts/train_all.py --queue-id 20261026-stage1-all-baselines-v1
python scripts/manage_models.py init-run segresnet --run-id stage1-segresnet-seed42
```

預設驗證會檢查模型註冊表、轉接器、設定檔和本機初始化權重，尚未安裝的後端
會標記為待處理。加入 `--runtime` 後，會依模型要求 PyTorch、MONAI、
Transformers 與 nnU-Net。非嚴格驗證允許 `patch_size`、`batch_size` 和
nnU-Net 資料集代號暫時未決定。模型冒煙測試和正式訓練前，必須以
`--runtime --strict` 作為檢查關卡。資料相依的數值只能在完成清洗後資料的
間距、尺寸分布與 GPU 記憶體測試後鎖定。

這一輪的 nnU-Net 由專案內轉接器建構，與另外四個模型使用同一套訓練配方。官方 `nnUNetv2_train` 只留在已完成的 128³ 實驗紀錄裡。
