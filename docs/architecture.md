# 系統架構

本專案將標準資料集建構、共用前處理、模型轉接器、訓練／評估、融合邏輯，
以及後續的 SegAgent 應用程式分開管理。模型轉接器可以調整張量排列方式和
模型專屬的填補方式，但不得重新定義共用前處理或真實標註。

第一階段現役模型是 nnU-Net、SegResNet、UNet++、Attention U-Net、V-Net，定義於
[`Stage1/Stage1_plan.md`](Stage1/Stage1_plan.md)。程式註冊與已退出的設定檔見
[`model_management.md`](model_management.md)。轉接器會延遲匯入所需後端，因此檢查設定時不必載入所有深度學習框架。
