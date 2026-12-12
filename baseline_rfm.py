"""RFM 等權排序。預設跑 CV 與 9 月驗證，設定凍結後才用 --test。"""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from data_loading import RFM, load_data
from metrics import ranking_metrics

OUTPUT = Path(__file__).resolve().parent / "outputs" / "baseline_rfm"


def fit_rfm(X):
    """每個訓練快照中的每筆顧客紀錄等權，僅以訓練特徵建立門檻。"""
    return X[list(RFM)].quantile([0.2, 0.4, 0.6, 0.8])


def score_rfm(X, thresholds):
    """等於門檻歸入數值較低區間，重複門檻會跳過空區間。"""
    scores = pd.DataFrame(index=X.index)
    for feature, name in zip(RFM, ("r_score", "f_score", "m_score")):
        bucket = np.searchsorted(thresholds[feature], X[feature], side="left")
        scores[name] = 5 - bucket if feature == "recency_days" else 1 + bucket
    scores["y_score"] = scores.sum(axis=1)
    return scores


def evaluation_sets(data, test):
    if test:
        yield "test", 0, data.refit.X, data.test.X, data.test.keys, data.test.y
        return
    train = data.train
    for fold, (fit, valid) in enumerate(data.cv, 1):
        yield ("cv", fold, train.X.iloc[fit], train.X.iloc[valid],
               train.keys.iloc[valid], train.y.iloc[valid])
    yield "val", 0, train.X, data.val.X, data.val.keys, data.val.y


def run(test=False):
    data = load_data(features=RFM)
    out = OUTPUT / ("test" if test else "development")
    out.mkdir(parents=True, exist_ok=True)
    records, predictions, thresholds = [], [], []
    for split, fold, train, X, keys, y in evaluation_sets(data, test):
        date, = keys["snapshot_date"].unique()
        start = perf_counter()
        cuts = fit_rfm(train)
        fitted = perf_counter()
        scores = score_rfm(X, cuts)
        elapsed = perf_counter() - fitted

        meta = dict(model="RFM Scoring", split=split, fold=fold)
        thresholds.append(cuts.rename_axis("quantile").reset_index().assign(
            **meta, snapshot_date=date, train_rows=len(train)))
        metrics = ranking_metrics(y, scores["y_score"], keys["customer_id"])
        records.append(dict(**meta, snapshot_date=date, n=len(y), k=(len(y)+9)//10,
                            positive_rate=y.mean(), **metrics,
                            train_seconds=fitted-start, inference_seconds=elapsed))
        # 確定性規則無亂數種子，保留共用欄位。
        pred = pd.concat([keys, scores], axis=1).assign(y_true=y, seed=None, **meta)
        pred = pred.sort_values(["y_score", "customer_id"], ascending=[False, True])
        pred["rank"] = np.arange(1, len(pred) + 1)
        predictions.append(pred)

    pd.concat(predictions, ignore_index=True).to_parquet(out / "predictions.parquet", index=False)
    pd.concat(thresholds, ignore_index=True).to_csv(out / "thresholds.csv", index=False)
    monthly = pd.DataFrame(records)
    monthly.to_csv(out / "monthly_summary.csv", index=False)
    print(monthly.round(6).to_string(index=False))
    if not test:
        cv = monthly.loc[monthly["split"] == "cv", "lift_at_10":]
        summary = cv.agg(["mean", "std"]).T
        summary.to_csv(out / "cv_summary.csv", index_label="metric")
        print(summary.round(6).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="以已成熟的 train + val 建立門檻，評估 final test")
    run(parser.parse_args().test)
