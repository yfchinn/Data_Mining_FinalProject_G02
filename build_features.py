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


def build(proc: Path) -> pd.DataFrame:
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
        for d in (30, 90):
            w = h[h["invoice_date"] >= cutoff - pd.Timedelta(days=d)]
            f[f"orders_{d}d"] = w.groupby("customer_id")["invoice"].nunique()
        w90 = h[h["invoice_date"] >= cutoff - pd.Timedelta(days=90)]
        f["spend_90d"] = w90.groupby("customer_id")["spend"].sum()
        f["n_distinct_skus"] = tx[tx["invoice_date"] < cutoff].groupby("customer_id")["stock_code"].nunique()
        r = returns[returns["invoice_date"] < cutoff].groupby("customer_id")["invoice"].nunique()
        f["return_invoices"] = r
        f[["orders_30d", "orders_90d", "spend_90d", "return_invoices"]] = (
            f[["orders_30d", "orders_90d", "spend_90d", "return_invoices"]].fillna(0))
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
    ap.add_argument("--out", type=Path, default=Path("data/features/snapshot_features.parquet"))
    ap.add_argument("--valid-date", default="2011-09-30")
    ap.add_argument("--test-date", default="2011-10-31")
    a = ap.parse_args()
    df = build(a.processed_dir)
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
