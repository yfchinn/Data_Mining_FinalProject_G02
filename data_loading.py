"""所有模型共用的月底快照與 expanding-window 時間切分。

    data = load_data()
    for fit_idx, val_idx in data.cv:
        model.fit(data.train.X.iloc[fit_idx], data.train.y.iloc[fit_idx])
        scores = model.predict_proba(data.train.X.iloc[val_idx])[:, 1]
    model.fit(data.train.X, data.train.y)
    scores = model.predict_proba(data.val.X)[:, 1]

data.cv 也可直接傳給 RandomizedSearchCV(cv=data.cv)，輸入須保持 train 原順序。
設定凍結後才用 data.refit 訓練並評估 data.test。每組 keys 與 X、y 逐列對齊。
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from build_features import PROPOSED_EXTRA

DEFAULT_PATH = Path(__file__).resolve().parent / "data/features/snapshot_features.parquet"
PROPOSED_PATH = DEFAULT_PATH.with_name("snapshot_features_proposed.parquet")
DATE = "snapshot_date"
TARGET = "repurchase_30d"
KEYS = ["customer_id", DATE]
RFM = ("recency_days", "frequency", "monetary")
PROPOSED = RFM + PROPOSED_EXTRA
FEATURES = RFM + (
    "tenure_days", "avg_order_value", "avg_gap_days", "orders_30d", "orders_90d",
    "spend_90d", "n_distinct_skus", "return_invoices", "return_ratio", "is_uk",
)
ALL_FEATURES = FEATURES + ("snapshot_month",)
VAL = pd.Timestamp("2011-09-30")
TEST = pd.Timestamp("2011-10-31")
HORIZON = pd.Timedelta(days=30)


@dataclass
class Dataset:
    X: pd.DataFrame
    y: pd.Series
    keys: pd.DataFrame


@dataclass
class Splits:
    train: Dataset
    val: Dataset
    test: Dataset
    refit: Dataset
    cv: list[tuple[np.ndarray, np.ndarray]]
    monthly: pd.DataFrame


def _validate(df):
    required = [*KEYS, TARGET, "split", *ALL_FEATURES]
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"缺少欄位 {sorted(missing)}")
    counts = df[required].drop(columns="avg_gap_days").isna().sum()
    if counts.any():
        raise ValueError(f"非預期缺失值 {counts[counts > 0].to_dict()}")
    if df.duplicated(KEYS).any():
        raise ValueError("customer_id × snapshot_date 重複")
    if not df[TARGET].isin([0, 1]).all():
        raise ValueError("repurchase_30d 必須為 0 或 1")
    dates = df[DATE]
    expected = pd.date_range("2009-12-31", TEST, freq=pd.offsets.MonthEnd())
    if set(dates) != set(expected):
        raise ValueError("必須包含 2009-12 至 2011-10 的 23 個月底快照")
    if not (df["snapshot_month"] == dates.dt.month).all():
        raise ValueError("snapshot_month 與快照日期不符")
    split = np.where(dates < VAL, "train", np.where(dates == VAL, "valid", "test"))
    if not df["split"].eq(split).all():
        raise ValueError("split 與實驗計畫日期不符，請檢查 build_features.py 的切分設定")
    for col in ALL_FEATURES:
        if not pd.api.types.is_numeric_dtype(df[col]) or np.isinf(df[col]).any():
            raise ValueError(f"{col} 必須是數值且不可含無限值")
    if (df["avg_gap_days"].isna() != df["frequency"].eq(1)).any():
        raise ValueError("avg_gap_days 應僅在 frequency = 1 時缺失")


def _folds(dates):
    """先切不重複月份，再轉成 train 的列位置。月底交易完整後才可用等號。"""
    months = pd.DatetimeIndex(dates.unique()).sort_values()
    splitter = TimeSeriesSplit(n_splits=5, test_size=1, gap=0)
    for past, future in splitter.split(months):
        cutoff = months[future[0]]
        mature = months[past][months[past] + HORIZON <= cutoff]
        if mature.empty:
            raise ValueError(f"{cutoff} 前無已成熟的訓練標籤")
        yield np.flatnonzero(dates.isin(mature)), np.flatnonzero(dates == cutoff)


def load_data(path=DEFAULT_PATH, *, features=FEATURES) -> Splits:
    """預設共用 13 欄。RFM 用 features=RFM，月份消融用 features=ALL_FEATURES。"""
    columns = list(features)
    if not columns or len(set(columns)) != len(columns) or set(columns) - set(ALL_FEATURES + PROPOSED):
        raise ValueError("請從 ALL_FEATURES 或 PROPOSED 選取不重複的特徵")
    df = pd.read_parquet(path)
    if DATE in df:
        df[DATE] = pd.to_datetime(df[DATE], errors="raise")
    _validate(df)
    for column in set(columns) - set(ALL_FEATURES):
        if column not in df or not pd.api.types.is_numeric_dtype(df[column]) or np.isinf(df[column]).any():
            raise ValueError(f"{column} 必須存在、是數值且不可含無限值")
        if column not in {"median_gap_days", "recency_over_median_gap"} and df[column].isna().any():
            raise ValueError(f"{column} 不可含缺失值")
    df = df.sort_values([DATE, "customer_id"], ignore_index=True)
    monthly = df.groupby(DATE).agg(
        split=("split", "first"), rows=(TARGET, "size"), positives=(TARGET, "sum"),
        positive_rate=(TARGET, "mean"), gap_present=("avg_gap_days", "count"),
    )
    monthly["gap_missing"] = monthly["rows"] - monthly.pop("gap_present")

    def subset(mask):
        rows = df.loc[mask].reset_index(drop=True)
        return Dataset(rows[columns], rows[TARGET], rows[KEYS])

    dates = df[DATE]
    train = subset(dates + HORIZON <= VAL)
    return Splits(
        train=train, val=subset(dates == VAL), test=subset(dates == TEST),
        refit=subset(dates + HORIZON <= TEST),
        cv=list(_folds(train.keys[DATE])), monthly=monthly,
    )


if __name__ == "__main__":
    data = load_data()
    print(data.monthly.round(4).to_string())
    dates = data.train.keys[DATE]
    for i, (fit, valid) in enumerate(data.cv, 1):
        print(f"Fold {i}  train 到 {dates.iloc[fit[-1]].date()} ({len(fit)})"
              f"  val {dates.iloc[valid[0]].date()} ({len(valid)})")
