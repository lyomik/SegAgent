# 封存：SegFormer 上的五種注意力

這是 MiT-B0 四級通道 32、64、160、256 的二維接法、公式與參數量。權重不能套到 Attention U-Net。現役三維接法在 [五種注意力模組](../Stage2/Attention_Modules.md)。排版頁 [Attention_Modules.html](../Stage2/Attention_Modules.html) 對的是這一份。

## SegFormer 的二維接法

下面從「插入位置」起，是更早一輪 SegFormer MiT-B0 的二維接法，通道 32、64、160、256。那一輪的權重不套到這一輪。可直接開啟的排版版本 [Attention_Modules.html](../Stage2/Attention_Modules.html) 對的是這一段。

本文依照 `src/segagent/attention/` 與 `configs/attention/` 的實際實作，說明每個模組讀哪些統計、寫出什麼形狀的權重，以及四個編碼級各增加多少參數。

符號全書共用。輸入特徵是 \(X\)，形狀 \((N, C, H, W)\)。\(\sigma\) 是 sigmoid，\(\delta\) 是 ReLU，\(\odot\) 是可廣播的逐元素相乘。五個模組都讓輸出與 \(X\) 同形狀。

## SegFormer 的插入位置

注意力接在 Mix Transformer 四個 stage 的輸出、MLP 解碼頭之前。設定檔裡的位置名稱是 `encoder_stage_outputs_before_decode_head`。四個 stage 各有自己的一份權重，通道數分別是 32、64、160、256。編碼器內部的高效自注意力維持原樣，與這五個外加模組不共用參數。

ImageNet 權重只寫入編碼器。注意力層在組網時新建。解碼頭仍把四級對齊到第一級的解析度、串接、再用 1×1 融合。

```mermaid
flowchart TB
    input["軸向切面"] --> enc["MiT-B0 編碼器"]
    enc --> s1["級 1"]
    enc --> s2["級 2"]
    enc --> s3["級 3"]
    enc --> s4["級 4"]
    s1 --> a1["注意力"]
    s2 --> a2["注意力"]
    s3 --> a3["注意力"]
    s4 --> a4["注意力"]
    a1 --> head["MLP 解碼頭"]
    a2 --> head
    a3 --> head
    a4 --> head
    head --> out["雙線性回到切面大小，2 類 logits"]
```

訓練分塊是 256×256。重疊分塊嵌入的步長使四級正好是 64²、32²、16²、8²。推論逐張送入完整軸向切面，邊長隨病例改變，通道數不變。SE、CBAM、ECA、CA 的參數與 \(H, W\) 無關。MHSA 的 query 數隨切面變大，key 數另有上限，見該節。

| 級 | 訓練解析度 | 通道 \(C\) | SE / CBAM 瓶頸 | CA 瓶頸 | MHSA 每頭維度 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 64×64 | 32 | 2 | 8 | 8 |
| 2 | 32×32 | 64 | 4 | 8 | 16 |
| 3 | 16×16 | 160 | 10 | 8 | 40 |
| 4 | 8×8 | 256 | 16 | 8 | 64 |

五個模組都只看當前這張切面的特徵圖，不在相鄰切片之間交換資訊。

## 對照

| 模組 | 權重從哪裡來 | 權重形狀 | 怎麼接回特徵 | 四級新增參數 |
| --- | --- | --- | --- | ---: |
| SE | 每個通道的全圖平均，再經兩層全連接 | \(C \times 1 \times 1\) | 一次相乘 | 12,576 |
| CBAM | 先做通道的平均與最大，再做 7×7 空間圖 | 先 \(C \times 1 \times 1\)，再 \(1 \times H \times W\) | 通道相乘後再空間相乘 | 12,424 |
| ECA | 每個通道的全圖平均，與索引相鄰的通道共用一組 1D 核 | \(C \times 1 \times 1\) | 一次相乘 | 12 |
| CA | 沿寬度平均得到列，沿高度平均得到行 | \(C \times H \times 1\) 與 \(C \times 1 \times W\) | 兩個方向同時相乘 | 13,376 |
| MHSA | 每個 query 與最多 256 個 key 的內積 | 每個位置一個 \(C\) 維增量 | 殘差相加 | 389,120 |

SE、CBAM、ECA、CA 的係數經過 sigmoid，落在 \((0, 1)\)，作用是保留或抑制既有激活。MHSA 的增量沒有這個上界，殘差路徑可以把新的特徵加進去。

## SE

Squeeze-and-Excitation 給每個通道一個純量，整張特徵圖共用。空間上的結節位置不會出現在權重裡；模組只回答「這一張切面上，這個通道要留下多少」。

\[
s = \mathrm{GAP}(X), \quad
h = \max(1, \lfloor C / 16 \rfloor), \quad
Y = X \odot \sigma(W_2 \, \delta(W_1 s))
\]

\(W_1\) 是 \(C \to h\) 的 1×1 卷積，\(W_2\) 是 \(h \to C\) 的 1×1 卷積，兩層都有 bias。中間是 ReLU。實作用 1×1 卷積，效果與兩層全連接相同，而且四級可以共用同一份程式。

四級的瓶頸 \(h\) 是 2、4、10、16。第 1 級把 32 個通道壓到 2 維再展開，通道之間的互動很窄。第 4 級是 256 → 16 → 256，容量最大。

每一級的參數是兩層權重再加上兩層 bias：

\[
2Ch + h + C
\]

| 級 | \(C\) | \(h\) | 參數 |
| --- | ---: | ---: | ---: |
| 1 | 32 | 2 | 162 |
| 2 | 64 | 4 | 580 |
| 3 | 160 | 10 | 3,370 |
| 4 | 256 | 16 | 8,464 |
| 合計 |  |  | 12,576 |

設定：`configs/attention/se.yaml`，`reduction_ratio: 16`。程式：`src/segagent/attention/se.py`。

## CBAM

Convolutional Block Attention Module 分兩步。第一步和 SE 一樣產生全圖共用的通道係數，但統計量同時用平均與最大，而且兩條路徑共用同一個 MLP。第二步把通道平均圖和通道最大圖串成 2 個通道，用一個 7×7 卷積寫出一張空間圖。這張空間圖對所有通道共用。

\[
\begin{aligned}
M_c &= \sigma\big(\mathrm{MLP}(\mathrm{AvgPool}(X)) + \mathrm{MLP}(\mathrm{MaxPool}(X))\big) \\
X' &= X \odot M_c \\
M_s &= \sigma\big(f^{7\times 7}([\mathrm{mean}_c(X'); \max_c(X')])\big) \\
Y &= X' \odot M_s
\end{aligned}
\]

MLP 的兩層 1×1 卷積沒有 bias，壓縮比同樣是 16。空間卷積輸入 2 通道、輸出 1 通道，沒有 bias，padding 為 3，所以 \(H, W\) 保持不變。核大小必須是奇數。

因此 CBAM 在一個模組裡把「哪個通道重要」和「哪個位置重要」拆開。它還不能表示「這個通道只在這個角落重要」：通道係數不隨位置變，空間係數不隨通道變。

7×7 在四級的意義差很多。第 1 級是 64×64，7 個像素是局部鄰域。第 4 級只有 8×8，同一個核已經蓋過特徵圖的大部分。

通道部分的參數是 \(2Ch\)，每一級再加 \(2 \times 7 \times 7 = 98\) 個空間參數。

| 級 | \(C\) | \(h\) | 通道 MLP | 空間卷積 | 合計 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 32 | 2 | 128 | 98 | 226 |
| 2 | 64 | 4 | 512 | 98 | 610 |
| 3 | 160 | 10 | 3,200 | 98 | 3,298 |
| 4 | 256 | 16 | 8,192 | 98 | 8,290 |
| 合計 |  |  | 12,032 | 392 | 12,424 |

四級合計比 SE 少 152 個參數。SE 的兩層 1×1 都有 bias，CBAM 的通道 MLP 沒有；CBAM 另用每級 98 個參數換一張空間圖。

設定：`configs/attention/cbam.yaml`，`reduction_ratio: 16`，`spatial_kernel_size: 7`。程式：`src/segagent/attention/cbam.py`。

## ECA

Efficient Channel Attention 仍給每個通道一個全圖共用的純量，所以它看不見結節在切面的哪裡。它和 SE 的差別在通道之間怎麼互動：先做全域平均池化，再沿通道索引做一次核大小為 3 的 1D 卷積。這 3 個權重在所有通道位置共用，每一級因此只有 3 個參數，四級一共 12 個。

\[
Y = X \odot \sigma(\mathrm{Conv1d}_{k=3}(\mathrm{GAP}(X)))
\]

卷積沒有 bias，padding 為 1。序列兩端看到的是零填充，第一個通道與最後一個通道各有一個鄰居來自填充。通道索引的相鄰是張量排法，不是一種事先定義的語義群組。

ECA-Net 論文常用的核大小隨通道數變：

\[
t = \left\lfloor \left|\frac{\log_2 C}{\gamma} + \frac{b}{\gamma}\right| \right\rfloor, \quad
k = \begin{cases} t & t \text{ 為奇數} \\ t + 1 & t \text{ 為偶數} \end{cases}
\]

\(\gamma = 2\)、\(b = 1\) 時，四級的自適應核是 3、3、5、5。本專案四級都固定為 3，因此第 3、4 級比該公式少一檔鄰域。

| 級 | \(C\) | 自適應 \(k\) | 本專案 \(k\) | 參數 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 32 | 3 | 3 | 3 |
| 2 | 64 | 3 | 3 | 3 |
| 3 | 160 | 5 | 3 | 3 |
| 4 | 256 | 5 | 3 | 3 |
| 合計 |  |  |  | 12 |

相對基準模型 3,714,658 個參數，ECA 的增量是 0.0003%。

設定：`configs/attention/eca.yaml`，`kernel_size: 3`。程式：`src/segagent/attention/eca.py`。

## CA

Coordinate Attention 把位置留在通道權重裡。它不做一張任意的 \(H \times W\) 圖，而是為每個通道各寫一條列係數和一條行係數，位置 \((i, j)\) 的空間權重是兩者的乘積：

\[
Y_{:,c,i,j} = X_{:,c,i,j} \cdot g^h_{c,i} \cdot g^w_{c,j}
\]

同一個通道上的二維權重是外積。交叉處最高，同時整列和整行也會被抬高。一個 CA 模組無法在單一通道上只點亮兩個互不相連、又不共享行列的小塊。

計算順序：

\[
\begin{aligned}
z^h &= \mathrm{mean}_{W}(X) && \in \mathbb{R}^{N \times C \times H \times 1} \\
z^w &= \mathrm{mean}_{H}(X) && \in \mathbb{R}^{N \times C \times 1 \times W}
\end{aligned}
\]

實作把 \(z^w\) 轉成 \((N, C, W, 1)\)，沿長度維和 \(z^h\) 串接，得到長度 \(H + W\) 的一條特徵。共用變換是 1×1 卷積（無 bias）、BatchNorm2d、Hardswish。再依 \((H, W)\) 切開，行那一支轉回 \((N, C, 1, W)\)，兩支各自用帶 bias 的 1×1 卷積投回 \(C\) 個通道，經過 sigmoid。

Hardswish 是 \(x \cdot \mathrm{ReLU6}(x + 3) / 6\)。BatchNorm 含可學習的 scale 與 shift。

瓶頸寬度是

\[
h = \max(8, \lfloor C / 32 \rfloor)
\]

四級的 \(\lfloor C / 32 \rfloor\) 分別是 1、2、5、8，下限 8 全部生效。所以四級都壓到 8 個通道，壓縮比 32 在 MiT-B0 的這四個寬度上沒有再把瓶頸縮小。

參數是壓縮卷積 \(Ch\)、BatchNorm \(2h\)、兩支投影 \(2(hC + C)\)：

\[
3Ch + 2h + 2C
\]

\(h = 8\) 時可寫成 \(26C + 16\)。

| 級 | \(C\) | \(h\) | 參數 |
| --- | ---: | ---: | ---: |
| 1 | 32 | 8 | 848 |
| 2 | 64 | 8 | 1,680 |
| 3 | 160 | 8 | 4,176 |
| 4 | 256 | 8 | 6,672 |
| 合計 |  |  | 13,376 |

設定：`configs/attention/ca.yaml`，`reduction_ratio: 32`，`minimum_channels: 8`。程式：`src/segagent/attention/ca.py`。

## MHSA

這一層是加在 stage 輸出上的多頭自注意力。MiT 每個 block 裡面已有一組高效自注意力，鍵與值依 `sr_ratios` 8、4、2、1 做序列縮減。外加的 MHSA 使用另一組參數，query 保持該級的完整解析度，鍵與值則共享一張池化後的特徵圖，token 數不超過 256。

\[
Y = X + \mathrm{MHA}\big(\mathrm{LN}_q(Q),\, \mathrm{LN}_{kv}(K),\, \mathrm{LN}_{kv}(V)\big)
\]

\(Q\) 是 \(X\) 拉直後的每一個空間位置，共 \(HW\) 個。\(K\) 和 \(V\) 來自同一張圖：若 \(HW \le 256\) 就用原圖，否則用 adaptive average pooling 縮到不超過 256 個位置，再套同一個 LayerNorm。頭數是 4，dropout 是 0。`C` 必須能被 4 整除；32、64、160、256 都可以，每頭維度是 8、16、40、64。注意力是縮放點積，除數是 \(\sqrt{C/4}\)。

池化的邊長由 \(\sqrt{256 / (HW)}\) 估計，再把較長的一邊往下減，直到個數不超過 256。訓練分塊上的結果是：

| 級 | query | 池化後的 key / value | 每個 key 概括的區塊 |
| --- | ---: | --- | --- |
| 1 | 64×64 = 4,096 | 16×16 = 256 | 不重疊的 4×4 平均 |
| 2 | 32×32 = 1,024 | 16×16 = 256 | 不重疊的 2×2 平均 |
| 3 | 16×16 = 256 | 16×16，不池化 | 一個位置 |
| 4 | 8×8 = 64 | 8×8，不池化 | 一個位置 |

第 1 級若不做這層池化，鍵的個數是 4,096。上限把它降到 256，鍵的數量是完整解析度的 1/16。每個 query 仍能看到整張切面，只是高解析度級看到的是區塊平均，不是逐像素的鍵。

推論切面大於 256×256 時，通道數不變，query 變多，鍵仍停在 256。第 3、4 級在訓練分塊上不池化；切面一大，這兩級也會開始池化。

`MultiheadAttention` 的參數是 QKV 與輸出投影，含 bias，共 \(4C^2 + 4C\)。兩個 LayerNorm 再加 \(4C\)。每一級合計：

\[
4C^2 + 8C
\]

| 級 | \(C\) | \(4C^2\) | LayerNorm 與 bias | 合計 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 32 | 4,096 | 256 | 4,352 |
| 2 | 64 | 16,384 | 512 | 16,896 |
| 3 | 160 | 102,400 | 1,280 | 103,680 |
| 4 | 256 | 262,144 | 2,048 | 264,192 |
| 合計 |  |  |  | 389,120 |

第 4 級單獨佔了 MHSA 新增參數的 67.9%。另外四個模組的增量都低於基準的 0.4%，MHSA 是 10.48%。基準 3,714,658 加上 389,120 等於結果表中的 4,103,778。

設定：`configs/attention/mhsa.yaml`，`num_heads: 4`，`max_kv_tokens: 256`，`dropout: 0.0`。程式：`src/segagent/attention/mhsa.py`。

## 參數量對帳

下表用各模組的 `parameters()` 逐級加總，再加到基準模型 3,714,658。總數與 [第二階段成績](stage2_segformer.md) 的參數量一欄相同。

| 模組 | 級 1 | 級 2 | 級 3 | 級 4 | 新增 | 模型總參數 | 佔基準 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SE | 162 | 580 | 3,370 | 8,464 | 12,576 | 3,727,234 | 0.34% |
| CBAM | 226 | 610 | 3,298 | 8,290 | 12,424 | 3,727,082 | 0.33% |
| ECA | 3 | 3 | 3 | 3 | 12 | 3,714,670 | 0.0003% |
| CA | 848 | 1,680 | 4,176 | 6,672 | 13,376 | 3,728,034 | 0.36% |
| MHSA | 4,352 | 16,896 | 103,680 | 264,192 | 389,120 | 4,103,778 | 10.48% |

## 初始化時特徵怎麼被改寫

五個模組都用 PyTorch 預設初始化，第一個 step 就會改動編碼器輸出。以標準常態輸入做一次前向，四級的幅度大致如下。

SE 和 ECA 各經過一次 sigmoid。卷積輸出靠近 0 時，係數靠近 1/2，特徵幅度約剩一半。CBAM 連乘通道閘和空間閘，CA 連乘列閘和行閘；預設初始化下，CBAM 的輸出幅度約是輸入的 0.16～0.29，CA 約是 0.25。MHSA 走殘差，輸出與輸入之差的平均值約是輸入標準差的 3%～5%，輸出標準差仍接近輸入。

閘門沒有加性捷徑，預訓練特徵會先被縮放。MHSA 的捷徑讓原特徵繼續進解碼器，增量另外加上去。

## 程式位置

| 項目 | 路徑 |
| --- | --- |
| SE | `src/segagent/attention/se.py` |
| CBAM | `src/segagent/attention/cbam.py` |
| ECA | `src/segagent/attention/eca.py` |
| CA | `src/segagent/attention/ca.py` |
| MHSA | `src/segagent/attention/mhsa.py` |
| 依設定組裝 | `src/segagent/attention/factory.py` |
| 接到四個 stage | `src/segagent/models/segformer/adapter.py` |
| 五份設定 | `configs/attention/{se,cbam,eca,ca,mhsa}.yaml` |

組裝時讀 `model.config.hidden_sizes`，為每個通道數各建一個模組。前向先跑編碼器並取出四級 hidden state，逐級經過注意力，再送進 `decode_head`。單通道 CT 會先複製成三通道，logits 再雙線性拉回切面大小。

## 文獻

實作對應的原始方法：

- Hu, J., Shen, L., and Sun, G. Squeeze-and-Excitation Networks. CVPR, 2018.
- Woo, S., Park, J., Lee, J.-Y., and Kweon, I. S. CBAM: Convolutional Block Attention Module. ECCV, 2018.
- Wang, Q., Wu, B., Zhu, P., Li, P., Zuo, W., and Hu, Q. ECA-Net: Efficient Channel Attention for Deep Convolutional Neural Networks. CVPR, 2020.
- Hou, Q., Zhou, D., and Feng, J. Coordinate Attention for Efficient Mobile Network Design. CVPR, 2021.
- Vaswani, A., et al. Attention Is All You Need. NeurIPS, 2017.

骨幹是 Xie 等人 NeurIPS 2021 的 SegFormer MiT-B0。編碼器層數、頭數與縮減比見 [已退出的結構](architectures_exited.md)。
