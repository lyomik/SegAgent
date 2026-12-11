# 第 04 週待辦｜10/30～11/05

**階段：** 第二階段完成與專家模型定案<br>
**週目標：** 完成 CA、MHSA，選出三個注意力專家模型。<br>
**輸入：** 基準模型與第 03 週的三個注意力版本<br>
**完成狀態：** ✅ 已完成

## 1. 剩餘注意力實驗

- [x] 完成 CA 的架構適配與冒煙測試。
- [x] 完成基準模型加 CA 的訓練、推論與評估。
- [x] 完成 MHSA 的架構適配與冒煙測試。
- [x] 完成基準模型加 MHSA 的訓練、推論與評估。
- [x] 保存兩組檢查點、設定檔、日誌與預測結果。
- [x] 檢查五種注意力模組的實驗規範一致性。

## 2. 複驗與互補性分析

- [x] 對驗證表現排名靠前的版本進行隨機種子複驗。
- [x] 計算平均值、標準差及相對基準模型的提升。
- [x] 建立五個版本的個案層級指標矩陣。
- [x] 計算模型預測之間的成對 Dice／IoU。
- [x] 找出各模型獨有的成功與失敗案例。
- [x] 比較效能增益與額外計算成本。
- [x] 排除表現不穩定或與其他模型高度重複的版本。

## 3. 專家模型選擇與封版

- [x] 固定專家模型 0 為未加入注意力模組的基準模型。
- [x] 選出三個兼具表現與互補性的注意力專家模型。
- [x] 指定專家模型 1～3 的固定順序與名稱。
- [x] 鎖定四個專家模型的檢查點與設定檔。
- [x] 以相同推論指令產生小批次結果。
- [x] 確認四組機率圖位於相同座標與數值尺度。

## 4. 文件與紀錄

- [x] 完成第二階段結果表與選擇理由。
- [x] 製作注意力模組效能／成本比較圖。
- [x] 更新論文第二階段方法與結果。
- [x] 建立第三階段所需的預測結果清單。

## 週末驗收

- [x] 五種注意力模組均有完整結果。
- [x] 專家模型 0～3 已鎖定且可批次推論。
- [x] 第三階段可直接讀取四組機率圖與遮罩。

**本週產物：** 第二階段最終表、互補性分析、四份專家模型清單、鎖定的檢查點。
**阻塞／備註：**

<!-- stage2-final-results:start -->
## 五種注意力結果（自動產生）

2026-11-01 舊配方：`experiments/stage2/evaluation/20261101-attention-round1-v1/stage2_results.md`。2026-11-14 新配方的 SE、ECA、CA 見 `experiments/stage2/evaluation/20261114-segformer-primary-v1/stage2_round1_results.md`，並寫在 [SegFormer 封存](../archive/stage2_segformer.md)。現役第二階段見 [第二階段成績](../results/stage2.md)。
<!-- stage2-final-results:end -->

<!-- stage3-expert-smoke:start -->
## 第三階段 expert 輸出驗收（自動產生）

小批次機率圖與遮罩：`experiments/stage3/experts/20261114-segformer-primary-v1`。
<!-- stage3-expert-smoke:end -->

<!-- stage2-replication-results:start -->
## 隨機種子複驗（自動產生）

隨機種子 42／43／44 結果：`experiments/stage2/evaluation/20261102-attention-replication-v1/stability_summary.md`。
<!-- stage2-replication-results:end -->
