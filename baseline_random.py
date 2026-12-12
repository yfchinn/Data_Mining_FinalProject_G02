"""Random Ranking，不使用特徵、無需訓練。

python3 baseline_random.py         # 五個 CV 驗證月及 holdout validation
python3 baseline_random.py --test  # 設定凍結後才單獨執行 final test
"""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from data_loading import load_data
from metrics import ranking_metrics

SEEDS = range(42, 72)
OUTPUT = Path(__file__).resolve().parent / "outputs" / "baseline_random"


def random_scores(n, seed, snapshot_date):
    """由 seed 和日期決定亂數序列，單獨重跑某月也能重現。"""
    date = pd.Timestamp(snapshot_date)
    rng = np.random.default_rng([seed, date.year, date.month, date.day])
    return rng.random(n)


def evaluation_sets(data, test):
    if test:
        yield "test", 0, data.test.keys, data.test.y
        return
    for fold, (_, idx) in enumerate(data.cv, 1):
        yield "cv", fold, data.train.keys.iloc[idx], data.train.y.iloc[idx]
    yield "val", 0, data.val.keys, data.val.y


def run(test=False):
    data = load_data()
    out = OUTPUT / ("test" if test else "development")
    out.mkdir(parents=True, exist_ok=True)
    records, predictions = [], []
    for split, fold, keys, labels in evaluation_sets(data, test):
        date, = keys["snapshot_date"].unique()
        y = labels.to_numpy()
        metadata = dict(model="Random Ranking", split=split, fold=fold)
        for seed in SEEDS:
            start = perf_counter()
            scores = random_scores(len(y), seed, date)
            elapsed = perf_counter() - start
            metrics = ranking_metrics(y, scores, keys["customer_id"])
            records.append(dict(**metadata, snapshot_date=date, seed=seed,
                                n=len(y), k=(len(y) + 9) // 10, positive_rate=y.mean(),
                                train_seconds=0.0, inference_seconds=elapsed, **metrics))
            predictions.append(keys.assign(y_true=y, y_score=scores, seed=seed, **metadata))

    pd.concat(predictions, ignore_index=True).to_parquet(out / "predictions.parquet", index=False)
    runs = pd.DataFrame(records)
    runs.to_csv(out / "metrics_by_seed.csv", index=False)
    # 每月先對各 seed 的指標取平均，避免將多次隨機分數平均後重新排序。
    columns = [*metrics, "inference_seconds"]
    groups = runs.groupby(["split", "fold", "snapshot_date", "n", "k", "positive_rate"])
    monthly = groups[columns].agg(["mean", "std"])
    monthly.columns = [f"{metric}_{stat}" for metric, stat in monthly.columns]
    monthly.to_csv(out / "monthly_summary.csv")
    means = groups[columns].mean()
    print(means.round(6).to_string())
    if not test:
        summary = means.loc["cv"].agg(["mean", "std"]).T
        summary.to_csv(out / "cv_summary.csv", index_label="metric")
        print("\n五個驗證月的平均與標準差")
        print(summary.round(6).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="只評估 final test")
    run(parser.parse_args().test)
