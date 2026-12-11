# 第三階段－層級一：固定式融合

## 實驗目的

層級一建立不依個案動態調整的固定式融合基準，用來評估多個專家模型的基礎融合效果，並作為層級二規則式系統與層級三代理的比較基準。

## 專家模型組成

2026-12-11 起，expert 0 固定為第一階段勝出的 Attention U-Net，含原有的 Oktay 閘，不含五個外加模組。expert 1 到 expert 3 從 SE、CBAM、ECA、CA、MHSA 裡選，規則與 [第二階段計畫](../Stage2/Stage2_plan.md) 相同：看 `val_select` 的 Dice 與 Sensitivity，分數接近時留錯誤型態互補的版本。權重只用 `val_meta`。五個外加模組還沒訓練完，專家名單尚未鎖定。

四個專家使用相同的資料切分、類別定義、輸入格式與輸出空間。

2026-12-08 曾把 expert 0 寫成舊配方 SegResNet；更早一輪是 SegFormer，入選 SE、ECA、CA。那兩輪的組成與成績已封存，不沿用。見 [SegResNet](../archive/segresnet_nodule_20261208.md) 與 [SegFormer 層級一](../archive/stage3_segformer_level1.md)。

## 固定融合方法

### 1. 硬投票

先將每個專家模型的輸出轉為離散分割遮罩，再對每個體素／像素進行多數決。若票數相同，需預先定義平手處理規則，例如採用平均機率或指定優先專家模型。

### 2. 機率平均

對四個專家模型的類別機率圖取算術平均，再以固定閾值或 `argmax` 產生最終分割：

$$
p_{ensemble}(x)=\frac{1}{N}\sum_{i=1}^{N}p_i(x)
$$

其中 $N=4$，$p_i(x)$ 為第 $i$ 個專家模型對位置 $x$ 的預測機率。

### 3. 加權機率平均

依據驗證集表現為每個專家模型指定固定權重：

$$
p_{ensemble}(x)=\sum_{i=1}^{N}w_i p_i(x), \qquad
w_i \ge 0, \qquad \sum_{i=1}^{N}w_i=1
$$

權重只能使用 `val_meta` 決定，不得用 `val_select` 或測試集調整。`val_select` 已經用來挑 checkpoint 與骨幹。硬投票的平手優先序預設是 expert 0，也就是未加這五個外加模組的 Attention U-Net。

## 評估方式

- 使用 Dice、Sensitivity、HD95、Precision 與 Specificity 比較三種融合方法。
- 同時與四個單一專家模型的結果比較，確認融合是否帶來穩定增益。
- 記錄不同病灶大小下的表現，觀察固定融合是否偏向特定案例。
- 保存各專家模型的機率圖、離散遮罩與最終融合遮罩，供層級二與層級三使用。

成績見 [層級一成績](../results/stage3_level1.md)。

