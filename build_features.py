"""
EFA 特徵計算：在每個月底快照日，只用「快照日當天以前」的交易計算顧客特徵。

輸入（組員 preprocess.py 的輸出，不修改）：
  data/processed/transactions_clean.parquet
  data/processed/transactions_cancelled.parquet
  data/processed/snapshots_labels.parquet
輸出：
  data/features/snapshot_features.parquet   每列 = (customer_id, snapshot_date) + 特徵 + 標籤 + split

暫定切分（之後依 §6 調整 --valid-date / --test-date 即可）：
  train = 2009-12-31 ~ 2011-08-31（21 份）
  valid = 2011-09-30
  test  = 2011-10-31
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


WINDOWS = (30, 60, 90)
PROPOSED_EXTRA = (
    "median_gap_days", "recency_over_median_gap",
    *(f"orders_{days}d" for days in WINDOWS),
    *(f"spend_{days}d" for days in WINDOWS),
    "orders_30d_change", "spend_30d_change",
)


def build(proc: Path, *, proposed: bool = False) -> pd.DataFrame:
    tx = pd.read_parquet(proc / "transactions_clean.parquet",
                         columns=["invoice", "stock_code", "invoice_date", "customer_id",
                                  "country", "total_amount"])
    cx = pd.read_parquet(proc / "transactions_cancelled.parquet",
                         columns=["invoice", "invoice_date", "customer_id", "is_product_code"])
    labels = pd.read_parquet(proc / "snapshots_labels.parquet",
                             columns=["customer_id", "snapshot_date", "repurchase_30d"])

    inv = (tx.groupby(["customer_id", "invoice"], as_index=False)
             .agg(invoice_date=("invoice_date", "min"), spend=("total_amount", "sum"),
                  country=("country", "first")))
    returns = (cx[cx["is_product_code"]]
               .groupby(["customer_id", "invoice"], as_index=False)["invoice_date"].min())

    rows = []
    for snap in sorted(labels["snapshot_date"].unique()):
        cutoff = pd.Timestamp(snap) + pd.Timedelta(days=1)   # 只看快照日當天（含）以前
        h = inv[inv["invoice_date"] < cutoff]
        g = h.groupby("customer_id")
        f = pd.DataFrame({
            "first_date": g["invoice_date"].min(),
            "last_date": g["invoice_date"].max(),
            "frequency": g["invoice"].nunique(),
            "monetary": g["spend"].sum(),
        })
        f["recency_days"] = (cutoff - f["last_date"]).dt.total_seconds() / 86400
        f["tenure_days"] = (cutoff - f["first_date"]).dt.total_seconds() / 86400
        f["avg_order_value"] = f["monetary"] / f["frequency"]
        span = (f["last_date"] - f["first_date"]).dt.total_seconds() / 86400
        f["avg_gap_days"] = np.where(f["frequency"] > 1, span / (f["frequency"] - 1), np.nan)
        window_cols = []
        for d in WINDOWS if proposed else (30, 90):
            w = h[h["invoice_date"] >= cutoff - pd.Timedelta(days=d)]
            window = w.groupby("customer_id")
            orders_col, spend_col = f"orders_{d}d", f"spend_{d}d"
            f[orders_col] = window["invoice"].nunique()
            window_cols.append(orders_col)
            if proposed or d == 90:
                f[spend_col] = window["spend"].sum()
                window_cols.append(spend_col)
        f[window_cols] = f[window_cols].fillna(0)
        if proposed:
            purchase_days = h[["customer_id"]].assign(purchase_day=h["invoice_date"].dt.normalize())
            purchase_days = purchase_days.drop_duplicates().sort_values(["customer_id", "purchase_day"])
            gaps = purchase_days.groupby("customer_id")["purchase_day"].diff().dt.days
            f["median_gap_days"] = gaps.groupby(purchase_days["customer_id"]).median()
            f["recency_over_median_gap"] = f["recency_days"] / f["median_gap_days"]
            # The preceding 30 days are the part of the 60-day window outside the recent 30 days.
            f["orders_30d_change"] = f["orders_30d"] - (f["orders_60d"] - f["orders_30d"])
            f["spend_30d_change"] = f["spend_30d"] - (f["spend_60d"] - f["spend_30d"])
        f["n_distinct_skus"] = tx[tx["invoice_date"] < cutoff].groupby("customer_id")["stock_code"].nunique()
        r = returns[returns["invoice_date"] < cutoff].groupby("customer_id")["invoice"].nunique()
        f["return_invoices"] = r
        f["return_invoices"] = f["return_invoices"].fillna(0)
        f["return_ratio"] = f["return_invoices"] / f["frequency"]
        first_country = h.sort_values("invoice_date").groupby("customer_id")["country"].first()
        f["is_uk"] = (first_country == "United Kingdom").astype(int)
        f["snapshot_month"] = pd.Timestamp(snap).month
        f["snapshot_date"] = pd.Timestamp(snap)
        rows.append(f.drop(columns=["first_date", "last_date"]).reset_index())

    feats = pd.concat(rows, ignore_index=True)
    out = labels.merge(feats, on=["customer_id", "snapshot_date"], how="left", validate="1:1")
    assert out["frequency"].notna().all(), "快照中有顧客算不到特徵"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--proposed", action="store_true", help="Add purchase-cycle and 30/60/90-day features")
    ap.add_argument("--valid-date", default="2011-09-30")
    ap.add_argument("--test-date", default="2011-10-31")
    a = ap.parse_args()
    if a.out is None:
        name = "snapshot_features_proposed.parquet" if a.proposed else "snapshot_features.parquet"
        a.out = Path("data/features") / name
    df = build(a.processed_dir, proposed=a.proposed)
    v, t = pd.Timestamp(a.valid_date), pd.Timestamp(a.test_date)
    df["split"] = np.select([df["snapshot_date"] == t, df["snapshot_date"] == v,
                             df["snapshot_date"] < v], ["test", "valid", "train"], "unused")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    print(df.groupby("split").agg(rows=("customer_id", "size"),
                                  snapshots=("snapshot_date", "nunique"),
                                  pos_rate=("repurchase_30d", "mean")).round(4))


if __name__ == "__main__":
    main()
