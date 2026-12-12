# Data Mining Final Project — Method & Experimental Setup

## 1. 研究目標

使用 UCI Online Retail II 的歷史交易紀錄，預測既有顧客在月底快照之後 30 天內是否至少購買一次，並依預測分數排序，以支援有限行銷預算下的顧客篩選。這是自然回購傾向預測，不是行銷因果效果估計。

- Input：`data/features/snapshot_features.parquet`
- Sample：一筆 customer_id × snapshot_date
- Target：`repurchase_30d`（0/1）
- Output：回購分數與顧客排名
- Dataset：[Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii)
- Repository：[Data_Mining_FinalProject_G02](https://github.com/yfchinn/Data_Mining_FinalProject_G02)

## 2. 模型規劃（Chapter 5 — Method）

| Role | Model | Input | Output |
|---|---|---|---|
| Trivial Baseline | Random Ranking | 無 | 隨機排序分數 |
| Simple Baseline | RFM Scoring | R、F、M | RFM 排序分數 |
| Strong Baseline 1 | CatBoost | 共用完整特徵 | 回購預測分數 |
| Strong Baseline 2 | XGBoost | 共用完整特徵 | 回購預測分數 |
| Main Method | LightGBM | 共用完整特徵 | 回購預測分數 |

### 2.1 Random Ranking

不訓練模型，對每位顧客產生均勻分布 U(0,1) 的隨機分數，依分數由高至低排序。建議使用固定且共用的多組 seeds（例如 42–71），報告重複實驗平均值；理論期望 Lift@10% = 1、ROC-AUC = 0.5。

**適合原因：** 提供不使用顧客資訊的最低比較基準，檢驗其他方法是否具有實際排序能力。

### 2.2 RFM Scoring

以 Recency（距離最近購買的天數）、Frequency（歷史訂單數）、Monetary（歷史消費金額）衡量顧客價值。建議使用訓練集分位數建立各特徵 1–5 分的規則，R 越小分數越高，F、M 越大分數越高。三項等權加總，分數範圍 3–15。分位數重複時允許有效區間減少，固定邊界及同分排序規則；驗證與測試只套用已建立的規則。

**適合原因：** 符合零售顧客分析領域的經典方法，且現有特徵已包含 RFM；可檢驗複雜模型是否優於簡單商業規則。RFM 分數不是校準後的機率。

參考：[Chen, Sain & Guo (2012)](https://link.springer.com/article/10.1057/dbm.2012.17)；本方案是 RFM 排序的延伸，而非重現該文的 K-means 分群。

### 2.3 CatBoost

屬於 Gradient Boosting Decision Tree，預設採用對稱樹（同一深度共享分裂條件），並支援 Ordered Boosting 與類別特徵處理。使用 CatBoostClassifier、Logloss。

**適合原因：**可學習非線性顧客行為與特徵交互作用，提供不同樹結構的強基準。現有特徵以數值為主，因此類別編碼優勢有限，但仍值得實測；不必為了 CatBoost 刻意新增類別特徵。

參考：[Prokhorenkova et al. (2018)](https://arxiv.org/abs/1706.09516)

### 2.4 XGBoost

以逐步建立決策樹改善前一輪預測的梯度提升模型，具正則化、抽樣與缺失值處理機制。使用 XGBClassifier、binary:logistic。

**適合原因：** 適合結構化交易衍生特徵，可捕捉 RFM 與近期活動之間的非線性關係，作為 LightGBM 的直接競爭基準。

參考：[Chen & Guestrin (2016)](https://arxiv.org/abs/1603.02754)

### 2.5 LightGBM（Main Method）

採用 histogram-based GBDT，預設優先分裂增益最大的葉節點（leaf-wise），使用 LGBMClassifier、binary objective。

**適合原因：** 目前資料以數值特徵為主，具有缺失值與非線性關係；LightGBM 可原生處理數值缺失，且通常具有良好訓練效率，適合反覆執行時間交叉驗證、特徵消融及 SHAP。須限制樹深與葉節點數避免過擬合。主模型是事先指定的研究方法，不代表已證明優於其他模型。

參考：[Ke et al. (2017)](https://proceedings.neurips.cc/paper_files/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html)

## 3. Data Loading 與特徵字典

依先前已讀取的 `build_features.py`，目前有以下 14 個候選特徵；本次未重新檢查 GitHub 最新版本。

| Group | Feature | 定義 |
|---|---|---|
| RFM | recency_days | 快照日結束距離最近購買的天數 |
| RFM | frequency | 歷史不重複購買發票數 |
| RFM | monetary | 歷史購買金額總和 |
| Temporal | tenure_days | 快照日結束距離首次購買的天數 |
| Temporal | avg_gap_days | 首末購買時間差除以 frequency−1；僅購買一次時為 NaN |
| Temporal | orders_30d | 最近 30 天購買發票數 |
| Temporal | orders_90d | 最近 90 天購買發票數 |
| Temporal | spend_90d | 最近 90 天購買金額 |
| Behavioral | avg_order_value | monetary / frequency |
| Behavioral | n_distinct_skus | 歷史購買的不重複商品代碼數 |
| Behavioral | return_invoices | 歷史商品取消發票數 |
| Behavioral | return_ratio | 取消發票數 / 購買發票數；不是商品退貨率，可超過 1 |
| Context | is_uk | 首次購買國家是否為英國（0/1） |
| Seasonality | snapshot_month | 快照月份（1–12） |

建議三個樹模型先共用前 13 個特徵，月份另作消融；不將 customer_id、snapshot_date、split、repurchase_30d 作為模型輸入。保留 avg_gap_days 的 NaN 供樹模型原生處理。Data Loading 應檢查欄位、唯一鍵、日期、標籤、缺失值、各月樣本數及正樣本比例。

## 4. Experimental Setup（Chapter 6）

### 4.1 TimeSeriesSplit

採用 expanding-window TimeSeriesSplit，以排序後的不重複 snapshot_date 為切分單位，再映射回顧客資料列。建議 `n_splits=5, test_size=1, gap=0`，額外檢查訓練標籤是否已成熟：training snapshot + 30 days ≤ validation snapshot。若不成立，移除該訓練快照；等號成立的前提是月底交易完整取得後才訓練及預測。

依先前確認的 21 個訓練快照，預計如下：

| Fold | Train | CV Validation |
|---|---|---|
| 1 | 2009/12–2011/03 | 2011/04 |
| 2 | 2009/12–2011/04 | 2011/05 |
| 3 | 2009/12–2011/05 | 2011/06 |
| 4 | 2009/12–2011/06 | 2011/07 |
| 5 | 2009/12–2011/07 | 2011/08 |

外層 Holdout Validation：2011/09/30；Final Test：2011/10/31。先用 CV 調參，再以 holdout validation 確認設定；凍結後可統一以已成熟的 train+validation 重新訓練，最後評估 test。所有模型共用相同日期、評估樣本與排序規則。

### 4.2 Evaluation Metrics

| Metric | 用途 |
|---|---|
| Lift@10%（建議主指標） | 前 10% 顧客回購率 / 當月整體回購率 |
| Average Precision | 衡量正樣本排序品質 |
| ROC-AUC | 衡量正負樣本辨識能力 |
| Precision@10% | 前 10% 顧客實際回購比例 |
| Recall@10% | 前 10% 顧客涵蓋全部回購者的比例 |
| Training / Inference Time | 補充效率比較 |

每月 k = ceil(0.1 × N)，同分以固定 customer_id 順序打破；CV 報告各月指標及 mean ± SD。Decision Threshold 可暫定 Lift@10% ≥ 2，表示目標名單自然回購率至少為整體兩倍；需組內確認，不能解讀為行銷提升兩倍。

### 4.3 Hyperparameter Tuning

三個樹模型採相同 folds、主指標與相近搜尋預算（例如各 30 組 Random Search）。建議 seed=42；不使用 final test 調參或選擇模型。

| Model | 候選參數（初始建議） |
|---|---|
| CatBoost | iterations: 100/300/500；depth: 3/5/7；learning_rate: .01/.05/.1；l2_leaf_reg: 1/3/5/10 |
| XGBoost | n_estimators: 100/300/500；max_depth: 3/5/7；learning_rate: .01/.05/.1；subsample: .8/1；colsample_bytree: .8/1 |
| LightGBM | n_estimators: 100/300/500；max_depth: 3/5/7；num_leaves: 7/15/31/63（限制 ≤ 2^depth）；learning_rate: .01/.05/.1；min_child_samples: 20/50/100 |

CatBoost 與 XGBoost 先都完成開發集實驗，再決定正式報告是否保留兩者。保留完整實驗紀錄，不以 test 表現決定刪除哪個基準。

## 5. 延伸實驗與 SHAP（負責人待確認）

- Feature Ablation：依課程要求完成 Set A（raw/basic features，具體定義需確認）、Set B（training-fold-only top-k）、Set C（proposed features）。額外比較 RFM、RFM+Temporal、完整 13 特徵、加入月份的 14 特徵。固定 LightGBM 與一致評估流程。
- SHAP：模型凍結後，以 TreeSHAP 分析所有特徵；製作 mean absolute SHAP bar、beeswarm、dependence、waterfall。可補充群組重要度、跨 fold 穩定性及以顧客為單位 bootstrap 的 95% CI。
- Error Analysis：至少分析三個最嚴重的錯誤案例，使用實際標籤與局部 SHAP 說明。
- Significance：可在相同 test 顧客上做配對 bootstrap 比較主模型與最強基準；單月結果不能代表跨月份的不確定性。
- SHAP 反映模型預測依據，不是因果效果；高度相關特徵可能分攤重要度。不得利用 test SHAP 回頭挑選特徵。

## 6. 工作分工

| Task | Linda（工作 1） | 另一位組員（工作 2） |
|---|---|---|
| Data Loading / 欄位與品質檢查 | 負責 | 使用共用介面 |
| TimeSeriesSplit / 標籤成熟檢查 | 負責 | 使用共用 folds |
| Random Ranking | 負責 | — |
| RFM Scoring | 負責 | — |
| 共用 Evaluation Metrics | 負責（建議） | 使用共用函式 |
| CatBoost | — | 負責 |
| XGBoost | — | 負責 |
| LightGBM | — | 負責 |
| 三個樹模型調參 | — | 負責 |
| Feature Ablation / SHAP | 待確認 | 待確認 |
| 最終評估、結果整合 | 共同 | 共同 |
| Chapter 5 / 6 | 撰寫自己負責的方法及資料切分 | 撰寫樹模型及調參設定；共同整合 |

### 6.1 共用程式介面（建議，尚未建立）

```text
Data_Mining_FinalProject_G02/
├── preprocess.py                 # 既有
├── build_features.py             # 既有
├── efa_analysis.py                # 既有
├── data_loading.py                # Linda
├── temporal_split.py              # Linda
├── metrics.py                     # Linda
├── baseline_random.py             # Linda
├── baseline_rfm.py                # Linda
├── baseline_catboost.py           # 組員
├── baseline_xgboost.py            # 組員
├── train_lightgbm.py               # 組員
└── outputs/                       # 共用結果
```

共用輸出欄位：`customer_id, snapshot_date, y_true, y_score, model, fold, split, seed`。另保存每 fold 指標、最佳參數、特徵清單及模型版本。建議使用 `y_score` 而非 `probability`，因為 Random Ranking 和 RFM 並非機率模型。

### 6.2 執行順序

1. Linda 完成資料載入、日期切分、共用指標與介面規格，交付 folds 給組員。
2. Linda 平行完成 Random Ranking 與 RFM；組員完成 CatBoost、XGBoost、LightGBM。
3. 共同檢查開發集結果，決定 Strong Baselines 保留方式，確認消融及 SHAP 負責人。
4. 凍結特徵、超參數、排序規則與評估流程，執行最終 test。
5. 整合 Chapter 5/6，將預測檔案與分析結果交付 Chapter 7/8 負責人。

## 7. 待確認與限制

本文件依本次明確指定的模型及分工更新。5-fold、gap=0 加標籤成熟檢查、13 個主特徵、指標、搜尋預算、門檻及共用程式介面為建議設定，尚未經組內確認或實際執行。本次未重新讀取 GitHub 最新內容、未訓練模型、未修改 repository；特徵及日期依先前檢查的版本整理。Set A 的 raw feature 定義與 SHAP/消融負責人仍待確認。
