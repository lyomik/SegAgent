# SegAgent

SegAgent 是一個以 LIDC-IDRI 進行肺結節分割的可重現研究專案。專案將共用的
資料集建構與前處理流程，和各模型專屬的轉接器分離，確保所有受評模型都使用
等價的輸入與真實標註。

## 專案結構

- `configs/`：資料集、模型、注意力模組與各階段實驗設定。
- `data/`：原始、標準化與處理後的資料集（不納入 Git）。
- `src/segagent/`：可重用的資料、模型、訓練、評估、融合與代理程式碼。
- `scripts/`：命令列入口與各階段流程控制程式。
- `experiments/`：實驗執行輸出（不納入 Git）。
- `checkpoints/`：模型權重（不納入 Git）。
- `notebooks/`：探索性分析與視覺化筆記本。
- `docs/`：規格、計畫、成績與論文筆記。每份文件的用途見下方「文件」。
- `system/`：後續的 SegAgent 應用層。

## 文件

每類事實只維護一份。改數字時改出處，其他檔只放連結。

| 要查的事 | 出處 |
| --- | --- |
| 納入條件、標註、切分、共用影像 | [`docs/Stage1/Preprocess_Spec.md`](docs/Stage1/Preprocess_Spec.md) |
| 公開平測協議、文獻對照、合格線、全體積空標註政策 | [`docs/Stage1/Evaluation.md`](docs/Stage1/Evaluation.md) |
| 基準模型清單、設定歸屬、檢查點 | [`docs/model_management.md`](docs/model_management.md) |
| 日期、交付物、里程碑、封版限制 | [`docs/Timeline.md`](docs/Timeline.md) |
| IEEE ICASI 2027 投稿與註冊 | [`docs/ICASI2027.md`](docs/ICASI2027.md) |
| 每週完成狀態 | [`docs/TODO.md`](docs/TODO.md) |
| 比較用的指標 | [`docs/results/`](docs/results/) 只放現役輪次 |
| 已轉向的輪次 | [`docs/archive/`](docs/archive/) |
| 每次 run 的目錄與狀態 | [`docs/experiments.md`](docs/experiments.md) |
| 前處理怎麼跑 | [`docs/preprocessing.md`](docs/preprocessing.md) |

### 契約

- [`docs/Stage1/Preprocess_Spec.md`](docs/Stage1/Preprocess_Spec.md)：共用前處理與模型轉接器的界線，以及第一版納入條件、標註、切分、方向、間距與 HU。
- [`docs/Stage1/Evaluation.md`](docs/Stage1/Evaluation.md)：結節中心 64³ 的公開平測協議、同協議文獻數字、合格線，以及全體積評估的空標註算法。本專案成績不寫在這裡。
- [`docs/Stage1/Architectures.md`](docs/Stage1/Architectures.md)：現役五個模型實際組出的層級、通道、跳躍與初始化。已退出的結構在 [`docs/archive/architectures_exited.md`](docs/archive/architectures_exited.md)。
- [`docs/Stage1/Training_Recipes.md`](docs/Stage1/Training_Recipes.md)：各模型的優化器、學習率、週期、批次、分塊與損失，以及這次訓練佇列的執行狀況。
- [`docs/model_management.md`](docs/model_management.md)：現役基準模型、UNETR 退出紀錄、設定檔歸屬、檢查點目錄與管理命令。
- [`docs/Stage2/Attention_Modules.md`](docs/Stage2/Attention_Modules.md)：現役 Attention U-Net 上，SE、CBAM、ECA、CA、MHSA 的插入位置、張量形狀與參數量。SegFormer 的二維公式在 [`docs/archive/attention_modules_segformer.md`](docs/archive/attention_modules_segformer.md)；[`Attention_Modules.html`](docs/Stage2/Attention_Modules.html) 是那一輪的排版，數字以該封存 Markdown 為準。
- [`docs/architecture.md`](docs/architecture.md)：資料建構、前處理、轉接器、訓練與融合的分層。模型清單以 `model_management.md` 為準。

### 實驗設計

這些檔只寫目的、控制變因、流程與選擇規則。

- [`docs/Stage1/Stage1_plan.md`](docs/Stage1/Stage1_plan.md)：五個基準模型的比較設計與選模規則。
- [`docs/Stage2/Stage2_plan.md`](docs/Stage2/Stage2_plan.md)：五種注意力的比較設計，以及第三階段專家的選擇規則。
- [`docs/Stage3/Stage3_1_plan.md`](docs/Stage3/Stage3_1_plan.md)：層級一固定融合的專家組成、硬投票、機率平均與加權平均。
- [`docs/Stage3/Stage3_2_plan.md`](docs/Stage3/Stage3_2_plan.md)：層級二規則式融合的特徵、規則與流程。
- [`docs/Stage3/Stage3_3_plan.md`](docs/Stage3/Stage3_3_plan.md)：層級三代理的輸入、輸出、限制與消融設計。

### 成績

現役指標表只放在 `docs/results/`。`experiments/` 裡的 `*_results.md` 是該次 run 的原始輸出；跨模型比較以 `docs/results/` 為準。已轉向的輪次整份移到 `docs/archive/`，不再跟現役表寫在一起。

- [`docs/results/stage1.md`](docs/results/stage1.md)：這一輪 `val_select` 結節中心 64³ 的五個模型。2026-12-11 以各 `best.pt` 評 94 個結節，排名第一是 Attention U-Net。
- [`docs/results/stage2.md`](docs/results/stage2.md)：Attention U-Net 基準。五個外加模組還沒開跑，表內目前只有基準列。
- [`docs/results/stage3_level1.md`](docs/results/stage3_level1.md)、[`stage3_level2.md`](docs/results/stage3_level2.md)、[`stage3_level3.md`](docs/results/stage3_level3.md)：這一輪的融合、規則與代理還沒有成績，檔內只有待填。

舊輪次與仍會改寫它們的腳本：

| 封存 | 內容 | 會改寫它的腳本 |
| --- | --- | --- |
| [`stage1_before_20261204.md`](docs/archive/stage1_before_20261204.md) | 語意聯集目標的 64³，以及全體積滑動視窗 | 無 |
| [`stage2_unetpp_20261211.md`](docs/archive/stage2_unetpp_20261211.md) | 同日改用 UNet++ 當骨幹的注意力佇列 | 無 |
| [`segresnet_nodule_20261208.md`](docs/archive/segresnet_nodule_20261208.md) | 舊配方 SegResNet 的單結節協議，含層級一、層級二草稿 | `scripts/run_segresnet_stage23.py` |
| [`stage2_segformer.md`](docs/archive/stage2_segformer.md) | 2026-11-14 與 2026-11-01 的 SegFormer 注意力 | `scripts/summarize_stage2.py`、`scripts/summarize_stage2_replications.py` |
| [`stage3_segformer_level1.md`](docs/archive/stage3_segformer_level1.md) | SegFormer 專家的固定融合 | `scripts/run_stage3_level1.py` |
| [`stage3_segformer_level2.md`](docs/archive/stage3_segformer_level2.md) | SegFormer 專家的規則融合 | `scripts/run_stage3_level2.py` |
| [`stage3_segformer_level3.md`](docs/archive/stage3_segformer_level3.md) | 該路線到 2026-11-18 沒有層級三實驗 | 無 |
| [`attention_modules_segformer.md`](docs/archive/attention_modules_segformer.md) | MiT-B0 上的二維公式與參數量 | 無 |
| [`architectures_exited.md`](docs/archive/architectures_exited.md) | MedNeXt、SegFormer、Swin-UNETR、PVTFormer 的結構 | 無 |

### 操作、時程與封存

- [`docs/preprocessing.md`](docs/preprocessing.md)：稽核、標準資料、病人切分與共用前處理的執行順序、命令，以及 2026-10-18 稽核得到的案例數。數值契約見 `Preprocess_Spec.md`。
- [`docs/experiments.md`](docs/experiments.md)：`experiments/` 與 `checkpoints/` 的目錄契約，以及第一階段 run 日誌。
- [`docs/Timeline.md`](docs/Timeline.md)：2026-10-09 至 2026-12-31 的週次、交付物、里程碑，以及 12 月之後的修改限制。
- [`docs/ICASI2027.md`](docs/ICASI2027.md)：IEEE ICASI 2027 的摘要、全文、註冊費與發表規定。研討會日期以這份為準。
- [`docs/TODO.md`](docs/TODO.md)：十二週的狀態總表。勾選項在各週檔，日期在 `Timeline.md`。
- [`docs/todo/week01.md`](docs/todo/week01.md) 至 [`week12.md`](docs/todo/week12.md)：當週工作清單。部分週檔末尾有腳本寫入的結果區塊，那是當週快照；現行指標看 `docs/results/`。
- [`docs/archive/實驗進度報告_20261104.md`](docs/archive/實驗進度報告_20261104.md)：2026-11-04 進度快照，含同目錄的 [PDF](docs/archive/實驗進度報告_20261104.pdf) 與 [架構圖](docs/archive/實驗架構圖.png)。這份報告不再更新。同目錄其餘檔是後來轉向的實驗輪次。
- `docs/thesis_notes/`：論文筆記的空目錄，尚未放入檔案。

## 環境設定

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

可使用下列命令續傳 LIDC-IDRI：

```bash
python scripts/download_lidc_idri.py \
  --metadata data/raw/LIDC-IDRI/LIDC-IDRI_MetaData.csv \
  --output data/raw/LIDC-IDRI/dicom
```
