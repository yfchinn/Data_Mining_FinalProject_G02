# Online Retail II 顧客回購預測

## Final Test Results (October 2011)

**LightGBM achieved a Lift@10% of 2.903× and an Average Precision (AP) of 0.620.** Of the 564 customers it ranked in the top 10%, 427 repurchased within 30 days. The selected group had a repurchase rate of **75.71%**, compared with **26.08%** for all eligible customers. LightGBM identified **22 more** returning customers than XGBoost + RFM, the baseline with the highest test Lift.

| Method | Test Lift@10% | Test AP | Repurchasers in the top 10% | Meets the 2.0× Lift target |
|---|---:|---:|---:|:---:|
| [Random Ranking](outputs/baseline_random/test/) | 0.975 | 0.260 | 143.4 / 564 (mean) | No |
| [RFM Quantile Scoring](outputs/baseline_rfm/test/) | 2.434 | 0.497 | 358 / 564 | Yes |
| [CatBoost + Raw](outputs/baseline_catboost/test/) | 1.883 | 0.422 | 277 / 564 | No |
| [CatBoost + RFM](outputs/baseline_catboost/test_rfm/) | 2.706 | 0.587 | 398 / 564 | Yes |
| [XGBoost + Raw](outputs/baseline_xgboost/test/) | 1.707 | 0.415 | 251 / 564 | No |
| [XGBoost + RFM](outputs/baseline_xgboost/test_rfm/) | 2.754 | 0.586 | 405 / 564 | Yes |
| [LightGBM (proposed, 11 features)](outputs/lightgbm/test_proposed_no_activity_change/) | **2.903** | **0.620** | **427 / 564** | **Yes** |

The tree models were refit on **80,667 customer-month snapshots** from December 2009 through September 2011 whose 30-day outcomes were fully observed by the test cutoff. Each model used the hyperparameters selected by mean Lift@10% in training CV. The final evaluation used the same **5,633 customers** as of October 31, 2011, for all methods. Random Ranking results are averaged over 30 runs with seeds 42–71.

Lift@10% is the observed repurchase rate among the top 10% divided by the rate among all eligible customers in the same month. AP measures how well the full ranking prioritizes customers who repurchase. The test target was set in advance at **Lift@10% ≥ 2.0×**.

## 專案簡介

本專案使用 [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) 的交易資料。每月底對截至當時至少有一筆有效訂單的顧客打分，預測接下來 30 天是否會再次下單，並選出分數最高的 10% 顧客。

## Development Validation

We used five expanding-window CV folds with validation months from April through August 2011, followed by a separate September development holdout. Each fold trained only on snapshots whose 30-day outcomes were fully observed by the validation cutoff. CV values are reported as mean ± standard deviation across the five folds.

| Method | CV Lift@10% | CV AP | September Lift@10% | September AP | Repurchasers in the top 10% (September) |
|---|---:|---:|---:|---:|---:|
| [Random Ranking](outputs/baseline_random/development/) | 0.993 ± 0.018 | 0.181 ± 0.019 | 0.966 | 0.204 | About 107 / 542 (mean) |
| [RFM Quantile Scoring](outputs/baseline_rfm/development/) | 3.007 ± 0.242 | 0.429 ± 0.025 | 2.336 | 0.393 | 259 / 542 |
| [CatBoost + Raw](outputs/baseline_catboost/development_raw_search/) | 2.362 ± 0.138 | 0.363 ± 0.024 | 2.002 | 0.350 | 222 / 542 |
| [CatBoost + RFM](outputs/baseline_catboost/development_rfm_search/) | 3.443 ± 0.283 | 0.536 ± 0.017 | 2.841 | 0.492 | 315 / 542 |
| [XGBoost + Raw](outputs/baseline_xgboost/development_raw_search/) | 2.212 ± 0.184 | 0.343 ± 0.033 | 1.894 | 0.342 | 210 / 542 |
| [XGBoost + RFM](outputs/baseline_xgboost/development_rfm_search/) | 3.440 ± 0.268 | 0.531 ± 0.018 | 2.787 | 0.486 | 309 / 542 |
| [LightGBM + RFM](outputs/lightgbm/development_rfm_fixed/) | 3.400 ± 0.269 | 0.528 ± 0.018 | 2.769 | 0.490 | 307 / 542 |
| [LightGBM (11 features, fixed parameters)](outputs/lightgbm/development_proposed_no_activity_change_fixed/) | 3.641 ± 0.286 | 0.565 ± 0.010 | **3.013** | 0.521 | **334 / 542** |
| [LightGBM (proposed, 11 features, CV-tuned)](outputs/lightgbm/development_proposed_no_activity_change/) | **3.645 ± 0.254** | **0.566 ± 0.008** | 2.986 | **0.523** | 331 / 542 |

The September holdout included 5,412 eligible customers, with an overall repurchase rate of 20.45%. The CV-tuned LightGBM model identified 331 repurchasers among its top 542 customers, for a repurchase rate of 61.07%.

### Features and Hyperparameter Search

All methods used the same splits and metrics. RFM uses `recency_days`, `frequency`, and `monetary`, representing days since the latest valid order, the number of past valid orders, and cumulative spending. Raw uses the timestamp, country, stock code, quantity, and unit price from a representative line of the latest valid order as of each month-end. CatBoost + Raw and XGBoost + Raw serve as the raw-input baselines.

CatBoost and XGBoost each evaluated 30 randomly sampled hyperparameter combinations on both Raw and RFM. Within each model, the two feature sets used the same sampled combinations. The best configuration for each feature set was selected by mean five-fold Lift@10%.

| Model | Search Space |
|---|---|
| CatBoost | `iterations` 100/300/500, `depth` 3/5/7, `learning_rate` 0.01/0.05/0.1, `l2_leaf_reg` 1/3/5/10 |
| XGBoost | `n_estimators` 100/300/500, `max_depth` 3/5/7, `learning_rate` 0.01/0.05/0.1, `subsample` 0.8/1.0, `colsample_bytree` 0.8/1.0 |

| Baseline | Selected Hyperparameters |
|---|---|
| CatBoost + Raw | `iterations=300`, `depth=5`, `learning_rate=0.1`, `l2_leaf_reg=5` |
| CatBoost + RFM | `iterations=300`, `depth=3`, `learning_rate=0.01`, `l2_leaf_reg=3` |
| XGBoost + Raw | `n_estimators=100`, `max_depth=7`, `learning_rate=0.05`, `subsample=1.0`, `colsample_bytree=0.8` |
| XGBoost + RFM | `n_estimators=100`, `max_depth=3`, `learning_rate=0.01`, `subsample=0.8`, `colsample_bytree=0.8` |

The proposed LightGBM model uses 11 features. These include RFM, the median interval between consecutive purchase days, `recency_days / median_gap_days`, and order counts and spending over the preceding 30, 60, and 90 days. The interval and ratio are missing for customers with only one purchase day.

For LightGBM, we sampled 30 of 162 combinations with seed `42`. Trial 9 achieved the highest mean five-fold Lift@10% and was then evaluated on the September holdout. Compared with the fixed-parameter version, the tuned model achieved slightly higher CV Lift and slightly lower September Lift. [LightGBM search results](outputs/lightgbm/development_proposed_no_activity_change/cv_search.csv)

| Hyperparameter | Search Space | Selected Value |
|---|---|---:|
| `n_estimators` | 100, 300, 500 | 100 |
| `max_depth` | 5, 7 | 7 |
| `num_leaves` | 7, 15, 31 | 15 |
| `learning_rate` | 0.01, 0.05, 0.1 | 0.05 |
| `min_child_samples` | 20, 50, 100 | 100 |

## 重跑開發實驗

在專案根目錄使用 `uv`。若需要從原始 Excel 重建交易與顧客快照，先執行 `uv run --locked preprocess.py` 和 `uv run --locked build_features.py`。

```bash
uv sync --locked
uv run --locked baseline_random.py
uv run --locked baseline_rfm.py
for model in catboost xgboost; do
  for features in raw rfm; do
    uv run --locked baseline_catboost.py --model "$model" --feature-set "$features" --trials 30 \
      --output "outputs/baseline_$model/development_${features}_search"
  done
done
uv run --locked build_features.py --proposed
for features in rfm proposed-no-activity-change; do
  uv run --locked baseline_catboost.py --model lightgbm --feature-set "$features" --fixed-settings /dev/stdin <<'JSON'
{"best_params":{"n_estimators":300,"max_depth":5,"num_leaves":15,"learning_rate":0.05,"min_child_samples":50}}
JSON
done
uv run --locked baseline_catboost.py --model lightgbm --feature-set proposed-no-activity-change --trials 30
```

CatBoost、XGBoost 與 LightGBM 的開發實驗使用 CPU 和固定種子 `42`。各方法的輸出目錄包含逐月指標、CV 摘要和逐筆預測。

## Reproduce the Final Test

Use the `settings.json` files saved during development to keep the selected hyperparameters fixed. Outputs include test metrics and customer-level predictions. The tree-model outputs also record the refit period and the source of the selected settings.

```bash
for model in catboost xgboost; do
  for features in raw rfm; do
    uv run --locked baseline_catboost.py --model "$model" --feature-set "$features" --test \
      --fixed-settings "outputs/baseline_$model/development_${features}_search/settings.json"
  done
done
uv run --locked baseline_catboost.py --model lightgbm --feature-set proposed-no-activity-change --test \
  --fixed-settings outputs/lightgbm/development_proposed_no_activity_change/settings.json
uv run --locked baseline_random.py --test
uv run --locked baseline_rfm.py --test
```
