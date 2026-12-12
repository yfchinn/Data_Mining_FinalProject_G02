# 回購預測實驗交接｜Random、RFM 與樹模型共用流程

給負責 CatBoost、XGBoost（Strong Baselines）及 LightGBM（Main Method）的組員。

> **目前尚未使用 Final Test（2011/10/31）進行任何模型預測或評估。** 載入程式會切出測試集。以下結果只涵蓋 4–8 月的交叉驗證和 9 月的獨立驗證。請等所有模型的特徵、參數與排序規則凍結後，再一起評估 10 月。

我們要從每月底的既有顧客中，找出未來 30 天最可能回購的前 10%。**9 月同樣選 542 人，RFM 找到 259 位回購者，Random 平均約 107 位。** 樹模型請以相同名單大小和相同顧客比較，優先看 Lift@10%。

## 1. 新增檔案與結果位置

| 檔案 | 內容與用途 |
|---|---|
| [Final_Project_Experiment_Plan.md](Final_Project_Experiment_Plan.md) | 研究目標、模型分工、特徵字典、調參與最終評估規劃。部分設定仍待組內確認。 |
| [data_loading.py](data_loading.py) | 讀取快照、檢查欄位與標籤、固定資料順序，建立共用資料集及五折時間切分。 |
| [metrics.py](metrics.py) | 提供單月評估函式 `ranking_metrics`，統一前 10% 人數、同分規則及五個預測指標。 |
| [baseline_random.py](baseline_random.py) | 不用特徵，每月以 seeds 42–71 各產生一組均勻隨機分數，分別評估後取平均。 |
| [baseline_rfm.py](baseline_rfm.py) | 用各折訓練資料的 20%、40%、60%、80% 分位數評分。最近購買距今天數越少、訂單越多、累積金額越高，分數越高。三項各 1–5 分，等權加總 3–15 分。 |

RFM 只將已建立的門檻套用到驗證月。等於門檻時歸入數值較低的區間，重複門檻會跳過空區間。總分代表排序優先度，不能當作回購機率。

輸出目錄為 [Random 開發結果](outputs/baseline_random/development/) 與 [RFM 開發結果](outputs/baseline_rfm/development/)。

| 輸出檔 | 內容 |
|---|---|
| `predictions.parquet` | 逐筆顧客分數與真實標籤。Random 每組 seed 各一份紀錄，RFM 另附三項分數及名次。 |
| `monthly_summary.csv` | 各驗證月人數、前 10% 名單大小、回購率、指標與時間。Random 另列同月 30 次的標準差。 |
| `cv_summary.csv` | 五個 CV 月份的平均值與樣本標準差，不含 9 月。 |
| `metrics_by_seed.csv` | Random 專用，保留各月各 seed 的評估結果。 |
| `thresholds.csv` | RFM 專用，記錄每折與 9 月驗證所用的訓練筆數及分位數門檻。 |

在專案根目錄依序執行即可檢查切分並重跑開發實驗。輸入檔為 `data/features/snapshot_features.parquet`，重跑會更新各自的開發結果。

```bash
python3 data_loading.py
python3 baseline_random.py
python3 baseline_rfm.py
```

## 2. 樹模型如何使用 data_loading.py

每列是一位顧客在一個月底的快照，標籤 `repurchase_30d` 為未來 30 天是否至少回購一次。每組資料的 `.X`、`.y`、`.keys` 依列對齊，分別是特徵、標籤、顧客 ID 與快照日期。

| 介面 | 快照期間 | 筆數 | 使用時機 |
|---|---|---:|---|
| `data.train` | 2009/12–2011/08 | 75,255 | 在此範圍用 `data.cv` 調參，選定參數後用完整 train 擬合 |
| `data.val` | 2011/09 | 5,412 | 確認選定設定的表現 |
| `data.refit` | 2009/12–2011/09 | 80,667 | 設定凍結後，供最終重訓使用 |
| `data.test` | 2011/10 | 5,633 | 保留給最終評估 |

三個樹模型先使用 `load_data()` 預設的 13 欄。保留 `avg_gap_days` 的 NaN，排除 ID、日期、split、標籤及月份。若要做消融，從 `data_loading` 匯入 `RFM` 或 `ALL_FEATURES`，再以 `load_data(features=RFM)` 取三欄，或以 `load_data(features=ALL_FEATURES)` 取含月份的 14 欄。

### 交叉驗證與獨立驗證範例

以下函式接受已設定參數、支援 `fit` 與 `predict_proba` 的二元分類器。每組候選參數先跑 `evaluate_cv(model)`，選定後再呼叫 `evaluate_holdout(model)`。模型套件需另行安裝。

```python
import pandas as pd
from sklearn.base import clone
from data_loading import load_data
from metrics import ranking_metrics

data = load_data()
train = data.train

def evaluate_cv(model):
    rows = []
    for fold, (fit_idx, val_idx) in enumerate(data.cv, 1):
        estimator = clone(model)
        estimator.fit(train.X.iloc[fit_idx], train.y.iloc[fit_idx])
        scores = estimator.predict_proba(train.X.iloc[val_idx])[:, 1]
        keys = train.keys.iloc[val_idx]
        result = ranking_metrics(train.y.iloc[val_idx], scores, keys["customer_id"])
        rows.append({"fold": fold, **result})
    monthly = pd.DataFrame(rows).set_index("fold")
    return monthly, monthly.agg(["mean", "std"])

def evaluate_holdout(model):
    estimator = clone(model).fit(train.X, train.y)
    val = data.val
    scores = estimator.predict_proba(val.X)[:, 1]
    metrics = ranking_metrics(val.y, scores, val.keys["customer_id"])
    predictions = val.keys.assign(y_true=val.y, y_score=scores,
                                  model=type(model).__name__, split="val", fold=0)
    return metrics, predictions
```

儲存預測時請補上實際使用的 `seed`，CV 也沿用相同欄位，標為 `split="cv"`、`fold=1…5`。各模型請分開儲存，保留最佳參數、特徵清單及版本。

- `data.cv` 已按不重複月份做 expanding-window TimeSeriesSplit，再映射回 train 的列位置。直接用 `.iloc`，請勿洗牌、重排、刪列或自行按資料列重新切分。
- 每折僅納入「訓練快照日 + 30 天 ≤ 驗證快照日」的資料，假定月底當天交易完整。任何特徵篩選或需擬合的前處理都要在該折訓練區間完成。
- 若使用 `RandomizedSearchCV`，可傳入 `cv=data.cv`。要以 Lift@10% 選參數，需另外指定能對齊顧客 ID 的評分函式，或直接用上方迴圈比較各組平均 Lift。

## 3. Random 與 RFM 預測結果

### 五折交叉驗證

訓練起點固定為 2009/12。每月各占相同權重，Random 先對同月 30 組 seed 的指標取平均。下表的 SD 衡量五個月間的變化。

| Fold | 訓練截止 | 驗證月 | 驗證人數 | Random Lift@10% | RFM Lift@10% |
|---|---|---|---:|---:|---:|
| 1 | 2011/03 | 2011/04 | 4,797 | 0.9957 | 2.9676 |
| 2 | 2011/04 | 2011/05 | 4,908 | 0.9720 | 2.9693 |
| 3 | 2011/05 | 2011/06 | 5,016 | 1.0194 | 3.1248 |
| 4 | 2011/06 | 2011/07 | 5,117 | 0.9953 | 3.3149 |
| 5 | 2011/07 | 2011/08 | 5,224 | 0.9827 | 2.6580 |

| 指標 | Random CV 平均 ± SD | RFM CV 平均 ± SD | Random 9 月 | RFM 9 月 |
|---|---:|---:|---:|---:|
| **Lift@10%** | **0.9930 ± 0.0177** | **3.0069 ± 0.2416** | **0.9661** | **2.3362** |
| Average Precision | 0.1807 ± 0.0189 | 0.4292 ± 0.0246 | 0.2042 | 0.3928 |
| ROC-AUC | 0.4991 ± 0.0024 | 0.7905 ± 0.0150 | 0.4975 | 0.7458 |
| Precision@10% | 0.1782 ± 0.0177 | 0.5365 ± 0.0204 | 0.1976 | 0.4779 |
| Recall@10% | 0.0994 ± 0.0018 | 0.3009 ± 0.0241 | 0.0967 | 0.2340 |
| 訓練時間（毫秒） | 0 ± 0 | 3.495 ± 0.170 | 0 | 4.022 |
| 推論時間（毫秒） | 0.0416 ± 0.0028 | 1.235 ± 0.024 | 0.0424 | 1.162 |

### 怎麼讀這些指標

9 月共 5,412 位顧客，其中 1,107 位回購，整體回購率為 20.45%。每月選取人數為顧客數乘 10% 後無條件進位，9 月選 542 人。分數由高到低，同分按 customer_id 升冪。RFM 有 438 人同為最高 15 分，因此務必保留共用排序規則。

| 指標 | 衡量內容與 9 月結果 |
|---|---|
| **Lift@10%** | 名單回購率除以整體回購率。Random 的 0.9661 接近隨機期望 1。RFM 名單的回購率是整體的 2.34 倍。 |
| **Precision@10%** | 選中的人有多少會回購？RFM 為 259/542，約 47.79%。Random 平均為 19.76%。 |
| **Recall@10%** | 所有回購者中有多少被選中？RFM 為 259/1,107，涵蓋 23.40%。Random 涵蓋 9.67%。 |
| **Average Precision（AP）** | 以召回率增量加權各分數門檻的精確率。Random 的 0.2042 接近整體回購率，RFM 的 0.3928 顯示回購者更集中在排名前段。 |
| **ROC-AUC** | 隨機抽一位回購者與一位未回購者，衡量回購者得分較高的機率，同分計半。Random 約 49.75%，RFM 約 74.58%。 |
| **訓練時間** | Random 無須訓練，記為 0。RFM 計算分位數門檻耗時約 4.02 毫秒。樹模型請記錄擬合時間。 |
| **推論時間** | 產生整月分數耗時，Random 約 0.042 毫秒，RFM 約 1.16 毫秒。排除讀檔、名單排序、評估及寫檔，耗時會隨環境變動。 |
| **平均值與標準差（SD）** | CV 的 RFM Lift 平均 3.0069、跨月 SD 0.2416。Random 每月摘要的 SD 則衡量同月換 seed 的波動。兩者都不能直接當成信賴區間。 |

同一月份固定名單大小時，Lift、Precision、Recall 都由命中的回購人數決定。它們描述同一結果的不同面向。RFM 在 9 月比 Random 平均多找到約 152 位自然回購者，這個差額無法證明行銷活動額外帶來 152 筆回購。

## 4. 下一步與最終測試

請先比較三個樹模型的五折平均 Lift@10% 與跨月波動，再看 9 月能否超過 RFM 的 2.3362。RFM 的 9 月 Lift 低於五個 CV 月份，值得檢查樹模型是否也有相同現象，目前尚未確定原因。

**目前沒有 Test 成績。** 全組確認設定後，若採統一重訓方案，樹模型用 `data.refit` 重訓，再對 `data.test` 評估一次。兩個基準程式屆時才加上 `--test` 執行。請勿用 10 月結果回頭調參、選特徵或決定保留哪些模型。
