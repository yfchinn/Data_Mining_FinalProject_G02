"""
Section 3: Task Definition & Data — Deterministic Preprocessing & Snapshot Panel Builder.

This script performs leak-free, deterministic data cleaning on the UCI Online Retail II
dataset and builds the monthly customer snapshot panel (2009-12-31 to 2011-10-31, 23
month-end snapshots) for 30-day customer repurchase prediction.

Design principles:
- NO train/validation/test split is performed here (delegated to Section 6).
- NO distribution-dependent transforms (scaling, quantile capping, statistical
  imputation, target encoding) are performed here, preventing data leakage across time.
- Cancellations/returns (with known Customer ID) are preserved in a separate file
  (`transactions_cancelled.parquet`) for optional downstream feature engineering.
- All countries are retained.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Non-merchandise service fees, manual adjustments, discounts, and test SKUs
# verified directly against the raw dataset's non-5-digit StockCode values.
# Real merchandise SKUs with unusual codes (e.g., SP1002 "KID'S CHALKBOARD/EASEL",
# PADS "PADS TO MATCH ALL CUSHIONS") are intentionally kept.
NON_PRODUCT_CODES: set[str] = {
    "POST",
    "M",
    "C2",
    "ADJUST",
    "ADJUST2",
    "BANK CHARGES",
    "DOT",
    "TEST001",
    "TEST002",
    "D",
    "CRUK",
    "B",
    "S",
}

FIRST_SNAPSHOT_DATE = "2009-12-31"
LAST_SNAPSHOT_DATE = "2011-10-31"
HORIZON_DAYS = 30


def _snapshot_metrics(df: pd.DataFrame, step: str, reason: str) -> dict[str, Any]:
    """Compute standardized row/invoice/customer counts for the filtering log."""
    return {
        "step": step,
        "rows": int(len(df)),
        "unique_invoices": int(df["invoice"].nunique(dropna=True)),
        "unique_customers": int(df["customer_id"].nunique(dropna=True)),
        "unique_countries": int(df["country"].nunique(dropna=True)),
        "reason": reason,
    }


def load_raw_sheets(raw_xlsx: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load both worksheets from online_retail_II.xlsx with explicit string IDs."""
    dtypes = {"Invoice": str, "StockCode": str, "Description": str, "Country": str}
    s1 = pd.read_excel(raw_xlsx, sheet_name="Year 2009-2010", dtype=dtypes)
    s2 = pd.read_excel(raw_xlsx, sheet_name="Year 2010-2011", dtype=dtypes)
    return s1, s2


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename columns to snake_case and standardize basic types."""
    out = df.rename(
        columns={
            "Invoice": "invoice",
            "StockCode": "stock_code",
            "Description": "description",
            "Quantity": "quantity",
            "InvoiceDate": "invoice_date",
            "Price": "price",
            "Customer ID": "customer_id",
            "Country": "country",
        }
    ).copy()

    out["invoice"] = out["invoice"].astype(str).str.strip()
    out["stock_code"] = out["stock_code"].astype(str).str.strip().str.upper()
    out["description"] = out["description"].where(
        out["description"].notna(), pd.NA
    )
    mask_desc = out["description"].notna()
    out.loc[mask_desc, "description"] = (
        out.loc[mask_desc, "description"].astype(str).str.strip()
    )
    out["country"] = out["country"].astype(str).str.strip()
    out["invoice_date"] = pd.to_datetime(out["invoice_date"], errors="raise")
    out["quantity"] = pd.to_numeric(out["quantity"], errors="raise").astype("int64")
    out["price"] = pd.to_numeric(out["price"], errors="raise").astype("float64")

    # Convert numeric Customer IDs (e.g., 13085.0) to clean integer-string IDs ("13085")
    cid_num = pd.to_numeric(out["customer_id"], errors="coerce")
    out["customer_id"] = cid_num.astype("Int64").astype("string")

    return out


def clean_transactions(
    s1_raw: pd.DataFrame, s2_raw: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]], dict[str, Any]]:
    """
    Execute deterministic transaction-level cleaning without train/test splitting.

    Returns:
        transactions_clean: Valid positive product purchases with known customer_id.
        transactions_cancelled: Cancellation/return rows with known customer_id.
        filtering_log: Step-by-step row/invoice/customer attrition records.
        audit_details: Extra metadata (overlap counts, removed stock codes, etc.).
    """
    s1 = standardize_columns(s1_raw)
    s2 = standardize_columns(s2_raw)
    key_cols = [
        "invoice",
        "stock_code",
        "description",
        "quantity",
        "invoice_date",
        "price",
        "customer_id",
        "country",
    ]

    filtering_log: list[dict[str, Any]] = []
    audit_details: dict[str, Any] = {
        "sheet_1_rows": int(len(s1)),
        "sheet_1_date_min": str(s1["invoice_date"].min()),
        "sheet_1_date_max": str(s1["invoice_date"].max()),
        "sheet_2_rows": int(len(s2)),
        "sheet_2_date_min": str(s2["invoice_date"].min()),
        "sheet_2_date_max": str(s2["invoice_date"].max()),
    }

    combined = pd.concat([s1, s2], ignore_index=True)
    filtering_log.append(
        _snapshot_metrics(
            combined,
            "0_raw_combined",
            "Concatenated Year 2009-2010 and Year 2010-2011 worksheets.",
        )
    )

    # Step 1: Remove exact cross-sheet overlap window (2010-12-01 to 2010-12-09) from Sheet 1
    s2_start = s2["invoice_date"].min()
    s1_overlap_mask = s1["invoice_date"] >= s2_start
    n_overlap_s1 = int(s1_overlap_mask.sum())
    n_overlap_s2 = int((s2["invoice_date"] <= s1["invoice_date"].max()).sum())
    audit_details["overlap_window_start"] = str(s2_start)
    audit_details["overlap_window_end"] = str(s1["invoice_date"].max())
    audit_details["overlap_rows_in_sheet_1"] = n_overlap_s1
    audit_details["overlap_rows_in_sheet_2"] = n_overlap_s2

    s1_no_overlap = s1.loc[~s1_overlap_mask].copy()
    df = pd.concat([s1_no_overlap, s2], ignore_index=True)
    filtering_log.append(
        _snapshot_metrics(
            df,
            "1_remove_cross_sheet_overlap",
            f"Removed {n_overlap_s1:,} overlapping Dec 1-9, 2010 rows duplicated across both sheets.",
        )
    )

    # Step 2: Remove remaining exact duplicate rows within sheets
    n_before_dup = len(df)
    df = df.drop_duplicates(subset=key_cols, keep="first").reset_index(drop=True)
    n_within_dup = n_before_dup - len(df)
    audit_details["within_sheet_exact_duplicates_removed"] = int(n_within_dup)
    filtering_log.append(
        _snapshot_metrics(
            df,
            "2_remove_exact_duplicates",
            f"Removed {n_within_dup:,} exact duplicate line items.",
        )
    )

    # Step 3: Remove rows missing customer_id (cannot track individual repurchase)
    n_missing_cid = int(df["customer_id"].isna().sum())
    audit_details["missing_customer_id_rows_removed"] = n_missing_cid
    df = df.loc[df["customer_id"].notna()].copy()
    filtering_log.append(
        _snapshot_metrics(
            df,
            "3_drop_missing_customer_id",
            f"Dropped {n_missing_cid:,} rows without Customer ID (guest/anonymous orders and bad-debt adjustments).",
        )
    )

    # Compute deterministic line revenue
    df["total_amount"] = (df["quantity"] * df["price"]).round(4)

    # Step 4: Separate cancellations/returns into transactions_cancelled.parquet
    cancel_mask = df["invoice"].str.startswith("C") | (df["quantity"] <= 0)
    transactions_cancelled = df.loc[cancel_mask].copy()
    transactions_cancelled["is_product_code"] = ~transactions_cancelled[
        "stock_code"
    ].isin(NON_PRODUCT_CODES)
    transactions_cancelled = transactions_cancelled.sort_values(
        ["invoice_date", "invoice", "stock_code"]
    ).reset_index(drop=True)

    df = df.loc[~cancel_mask].copy()
    audit_details["cancelled_rows_separated"] = int(len(transactions_cancelled))
    audit_details["cancelled_product_rows"] = int(
        transactions_cancelled["is_product_code"].sum()
    )
    audit_details["cancelled_non_product_rows"] = int(
        (~transactions_cancelled["is_product_code"]).sum()
    )
    filtering_log.append(
        _snapshot_metrics(
            df,
            "4_separate_cancellations",
            f"Separated {len(transactions_cancelled):,} cancellation/return rows (C-prefix or Quantity <= 0) into transactions_cancelled.parquet.",
        )
    )

    # Step 5: Remove non-positive price rows (free giveaways / promotional adjustments)
    non_pos_price_mask = df["price"] <= 0
    n_non_pos_price = int(non_pos_price_mask.sum())
    audit_details["non_positive_price_rows_removed"] = n_non_pos_price
    df = df.loc[~non_pos_price_mask].copy()
    filtering_log.append(
        _snapshot_metrics(
            df,
            "5_drop_non_positive_price",
            f"Dropped {n_non_pos_price:,} positive-quantity rows with Price <= 0.",
        )
    )

    # Step 6: Remove non-product StockCodes (postage, manual adjustments, fees, tests)
    non_prod_mask = df["stock_code"].isin(NON_PRODUCT_CODES)
    removed_codes_counts = (
        df.loc[non_prod_mask, "stock_code"].value_counts().to_dict()
    )
    n_non_prod = int(non_prod_mask.sum())
    audit_details["non_product_rows_removed"] = n_non_prod
    audit_details["non_product_code_counts"] = {
        str(k): int(v) for k, v in removed_codes_counts.items()
    }
    transactions_clean = (
        df.loc[~non_prod_mask]
        .sort_values(["invoice_date", "invoice", "stock_code"])
        .reset_index(drop=True)
    )
    filtering_log.append(
        _snapshot_metrics(
            transactions_clean,
            "6_drop_non_product_codes",
            f"Dropped {n_non_prod:,} non-merchandise rows (postage, manual adjustments, carriage, bank charges, discounts, test SKUs).",
        )
    )

    # Add delta_rows column to filtering_log
    prev_rows = None
    for entry in filtering_log:
        entry["rows_removed"] = 0 if prev_rows is None else int(prev_rows - entry["rows"])
        prev_rows = entry["rows"]

    return transactions_clean, transactions_cancelled, filtering_log, audit_details


def build_monthly_snapshot_panel(
    transactions_clean: pd.DataFrame,
    first_snapshot: str = FIRST_SNAPSHOT_DATE,
    last_snapshot: str = LAST_SNAPSHOT_DATE,
    horizon_days: int = HORIZON_DAYS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build the leak-free monthly customer snapshot panel without train/test splitting.

    For each month-end snapshot_date t in [first_snapshot, last_snapshot]:
    - Cutoff boundary is cutoff_end = t + 1 day (00:00:00 of the next day).
    - Eligible population: all existing customers with at least one valid purchase
      strictly before cutoff_end (i.e., on or before calendar day t).
    - Target window: [cutoff_end, cutoff_end + horizon_days), covering exactly
      `horizon_days` full calendar days after t.
    - Primary target: `repurchase_30d` in {0, 1}.
    - Auxiliary targets (strictly prefixed `target_`):
      `target_order_count_30d` (distinct valid invoices) and `target_spend_30d`.
    """
    max_tx_date = transactions_clean["invoice_date"].max()
    snapshot_dates = pd.date_range(start=first_snapshot, end=last_snapshot, freq="ME")

    # Verify no right-censoring on the final snapshot
    last_window_end = snapshot_dates[-1] + pd.Timedelta(days=horizon_days)
    if last_window_end > max_tx_date.normalize():
        raise ValueError(
            f"Last snapshot {snapshot_dates[-1].date()} + {horizon_days}d "
            f"({last_window_end.date()}) exceeds max transaction date {max_tx_date}."
        )

    # Pre-aggregate to invoice level for fast, exact order counting
    invoices = (
        transactions_clean.groupby(["customer_id", "invoice"], as_index=False)
        .agg(
            invoice_date=("invoice_date", "min"),
            invoice_spend=("total_amount", "sum"),
        )
        .sort_values("invoice_date")
        .reset_index(drop=True)
    )

    first_purchase = invoices.groupby("customer_id", as_index=False)["invoice_date"].min()
    first_purchase = first_purchase.rename(columns={"invoice_date": "first_purchase_date"})

    panels: list[pd.DataFrame] = []
    monthly_stats: list[dict[str, Any]] = []

    for snap_date in snapshot_dates:
        cutoff_end = snap_date + pd.Timedelta(days=1)
        window_end_excl = cutoff_end + pd.Timedelta(days=horizon_days)

        # Eligible existing customers as of end of snap_date
        eligible = first_purchase.loc[
            first_purchase["first_purchase_date"] < cutoff_end, ["customer_id"]
        ].copy()

        # Future purchases strictly inside [cutoff_end, window_end_excl)
        future_inv = invoices.loc[
            (invoices["invoice_date"] >= cutoff_end)
            & (invoices["invoice_date"] < window_end_excl)
        ]
        future_agg = future_inv.groupby("customer_id", as_index=False).agg(
            target_order_count_30d=("invoice", "nunique"),
            target_spend_30d=("invoice_spend", "sum"),
        )

        snap_df = eligible.merge(future_agg, on="customer_id", how="left")
        snap_df["target_order_count_30d"] = (
            snap_df["target_order_count_30d"].fillna(0).astype("int32")
        )
        snap_df["target_spend_30d"] = (
            snap_df["target_spend_30d"].fillna(0.0).round(4).astype("float64")
        )
        snap_df["repurchase_30d"] = (
            snap_df["target_order_count_30d"] > 0
        ).astype("int8")
        snap_df["snapshot_date"] = snap_date
        snap_df["label_window_start"] = cutoff_end
        snap_df["label_window_end"] = window_end_excl - pd.Timedelta(days=1)

        snap_df = snap_df[
            [
                "customer_id",
                "snapshot_date",
                "label_window_start",
                "label_window_end",
                "repurchase_30d",
                "target_order_count_30d",
                "target_spend_30d",
            ]
        ]
        panels.append(snap_df)

        n_elig = len(snap_df)
        n_pos = int(snap_df["repurchase_30d"].sum())
        monthly_stats.append(
            {
                "snapshot_date": snap_date.strftime("%Y-%m-%d"),
                "label_window_start": cutoff_end.strftime("%Y-%m-%d"),
                "label_window_end": (window_end_excl - pd.Timedelta(days=1)).strftime(
                    "%Y-%m-%d"
                ),
                "eligible_customers": int(n_elig),
                "repurchase_positive": n_pos,
                "repurchase_negative": int(n_elig - n_pos),
                "repurchase_rate": round(n_pos / n_elig, 6) if n_elig > 0 else np.nan,
            }
        )

    snapshots_labels = (
        pd.concat(panels, ignore_index=True)
        .sort_values(["snapshot_date", "customer_id"])
        .reset_index(drop=True)
    )
    monthly_stats_df = pd.DataFrame(monthly_stats)
    return snapshots_labels, monthly_stats_df


def run_assertions(
    transactions_clean: pd.DataFrame,
    transactions_cancelled: pd.DataFrame,
    snapshots_labels: pd.DataFrame,
) -> None:
    """Validate data integrity and strict causal / anti-leakage guarantees."""
    # 1. Clean transaction invariants
    required_non_null = [
        "invoice",
        "stock_code",
        "quantity",
        "invoice_date",
        "price",
        "customer_id",
        "country",
        "total_amount",
    ]
    for col in required_non_null:
        assert transactions_clean[col].isna().sum() == 0, f"Null found in {col}"
    assert (transactions_clean["quantity"] > 0).all(), "Non-positive quantity in clean"
    assert (transactions_clean["price"] > 0).all(), "Non-positive price in clean"
    assert (transactions_clean["total_amount"] > 0).all(), "Non-positive total_amount"
    assert (~transactions_clean["invoice"].str.startswith("C")).all(), "C-invoice in clean"
    assert (~transactions_clean["stock_code"].isin(NON_PRODUCT_CODES)).all(), (
        "Non-product StockCode left in clean"
    )

    # 2. Cancelled transaction invariants
    assert transactions_cancelled["customer_id"].isna().sum() == 0
    assert (
        transactions_cancelled["invoice"].str.startswith("C")
        | (transactions_cancelled["quantity"] <= 0)
    ).all()

    # 3. Snapshot panel invariants
    assert (
        not snapshots_labels.duplicated(subset=["customer_id", "snapshot_date"]).any()
    ), "Duplicate (customer_id, snapshot_date) keys found"
    assert set(snapshots_labels["repurchase_30d"].unique()).issubset({0, 1})
    assert (
        snapshots_labels["repurchase_30d"]
        == (snapshots_labels["target_order_count_30d"] > 0).astype("int8")
    ).all()

    # 4. Causal eligibility check: every sampled customer must have purchased on or before snapshot_date
    first_tx = (
        transactions_clean.groupby("customer_id")["invoice_date"]
        .min()
        .rename("first_purchase_date")
    )
    check = snapshots_labels[["customer_id", "snapshot_date"]].merge(
        first_tx, on="customer_id", how="left"
    )
    assert check["first_purchase_date"].notna().all()
    assert (
        check["first_purchase_date"]
        < check["snapshot_date"] + pd.Timedelta(days=1)
    ).all(), "Customer included before first purchase!"

    # 5. Full 30-day label horizon check (no right-censoring)
    max_tx = transactions_clean["invoice_date"].max()
    assert (
        snapshots_labels["label_window_end"].max() <= max_tx.normalize()
    ), "Right-censored label window detected!"

    # 6. Exact 23 month-end snapshots
    assert snapshots_labels["snapshot_date"].nunique() == 23, (
        f"Expected 23 snapshots, got {snapshots_labels['snapshot_date'].nunique()}"
    )


def build_summary_stats(
    transactions_clean: pd.DataFrame,
    transactions_cancelled: pd.DataFrame,
    snapshots_labels: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build summary statistics table and JSON report for Section 3."""
    invoice_totals = transactions_clean.groupby("invoice").agg(
        customer_id=("customer_id", "first"),
        invoice_date=("invoice_date", "min"),
        order_amount=("total_amount", "sum"),
        order_items=("quantity", "sum"),
        distinct_skus=("stock_code", "nunique"),
    )
    cust_totals = transactions_clean.groupby("customer_id").agg(
        n_orders=("invoice", "nunique"),
        total_spend=("total_amount", "sum"),
        n_countries=("country", "nunique"),
    )

    def _dist_row(name: str, s: pd.Series, unit: str) -> dict[str, Any]:
        return {
            "variable": name,
            "unit": unit,
            "count": int(s.count()),
            "mean": round(float(s.mean()), 4),
            "std": round(float(s.std()), 4),
            "min": round(float(s.min()), 4),
            "p25": round(float(s.quantile(0.25)), 4),
            "median": round(float(s.median()), 4),
            "p75": round(float(s.quantile(0.75)), 4),
            "p99": round(float(s.quantile(0.99)), 4),
            "max": round(float(s.max()), 4),
        }

    summary_df = pd.DataFrame(
        [
            _dist_row("line_quantity", transactions_clean["quantity"], "units"),
            _dist_row("line_unit_price", transactions_clean["price"], "GBP"),
            _dist_row("line_total_amount", transactions_clean["total_amount"], "GBP"),
            _dist_row("order_total_amount", invoice_totals["order_amount"], "GBP"),
            _dist_row("order_total_items", invoice_totals["order_items"], "units"),
            _dist_row("order_distinct_skus", invoice_totals["distinct_skus"], "SKUs"),
            _dist_row("customer_total_orders", cust_totals["n_orders"], "orders"),
            _dist_row("customer_total_spend", cust_totals["total_spend"], "GBP"),
        ]
    )

    uk_rows = int((transactions_clean["country"] == "United Kingdom").sum())
    uk_custs = int(
        transactions_clean.loc[
            transactions_clean["country"] == "United Kingdom", "customer_id"
        ].nunique()
    )
    multi_country_custs = int((cust_totals["n_countries"] > 1).sum())

    top5_orders = (
        invoice_totals.nlargest(5, "order_amount")
        .reset_index()
        .assign(invoice_date=lambda d: d["invoice_date"].astype(str))
        .to_dict(orient="records")
    )

    overall_pos = int(snapshots_labels["repurchase_30d"].sum())
    overall_n = int(len(snapshots_labels))

    summary_meta: dict[str, Any] = {
        "clean_transactions": {
            "rows": int(len(transactions_clean)),
            "unique_invoices": int(transactions_clean["invoice"].nunique()),
            "unique_customers": int(transactions_clean["customer_id"].nunique()),
            "unique_stock_codes": int(transactions_clean["stock_code"].nunique()),
            "unique_countries": int(transactions_clean["country"].nunique()),
            "date_min": str(transactions_clean["invoice_date"].min()),
            "date_max": str(transactions_clean["invoice_date"].max()),
            "missing_description_rows": int(
                transactions_clean["description"].isna().sum()
            ),
            "uk_row_share": round(uk_rows / len(transactions_clean), 6),
            "uk_customer_share": round(
                uk_custs / transactions_clean["customer_id"].nunique(), 6
            ),
            "customers_with_multiple_countries": multi_country_custs,
            "top_5_orders_by_amount_gbp": top5_orders,
        },
        "cancelled_transactions": {
            "rows": int(len(transactions_cancelled)),
            "unique_invoices": int(transactions_cancelled["invoice"].nunique()),
            "unique_customers": int(transactions_cancelled["customer_id"].nunique()),
            "product_code_rows": int(transactions_cancelled["is_product_code"].sum()),
            "non_product_code_rows": int(
                (~transactions_cancelled["is_product_code"]).sum()
            ),
        },
        "snapshot_panel": {
            "total_rows": overall_n,
            "unique_customers": int(snapshots_labels["customer_id"].nunique()),
            "num_snapshots": int(snapshots_labels["snapshot_date"].nunique()),
            "first_snapshot_date": str(
                snapshots_labels["snapshot_date"].min().date()
            ),
            "last_snapshot_date": str(
                snapshots_labels["snapshot_date"].max().date()
            ),
            "horizon_days": HORIZON_DAYS,
            "positive_count": overall_pos,
            "negative_count": int(overall_n - overall_pos),
            "positive_rate": round(overall_pos / overall_n, 6),
            "train_test_split_applied": False,
        },
    }
    return summary_df, summary_meta


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Section 3 deterministic preprocessing & monthly snapshot builder (no train/test split)."
    )
    default_root = Path(__file__).resolve().parent
    parser.add_argument(
        "--raw-xlsx",
        type=Path,
        default=default_root / "data" / "online_retail_II.xlsx",
        help="Path to raw online_retail_II.xlsx",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=default_root / "data" / "processed",
        help="Directory to save processed parquet files and audit reports.",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/5] Loading raw Excel workbook: {args.raw_xlsx}")
    s1_raw, s2_raw = load_raw_sheets(args.raw_xlsx)

    print("[2/5] Running deterministic transaction-level cleaning (all countries, no split)...")
    (
        transactions_clean,
        transactions_cancelled,
        filtering_log,
        audit_details,
    ) = clean_transactions(s1_raw, s2_raw)

    print(
        f"[3/5] Building monthly snapshot panel ({FIRST_SNAPSHOT_DATE} to {LAST_SNAPSHOT_DATE}, "
        f"horizon={HORIZON_DAYS}d)..."
    )
    snapshots_labels, monthly_stats_df = build_monthly_snapshot_panel(
        transactions_clean,
        first_snapshot=FIRST_SNAPSHOT_DATE,
        last_snapshot=LAST_SNAPSHOT_DATE,
        horizon_days=HORIZON_DAYS,
    )

    print("[4/5] Running integrity and anti-leakage assertions...")
    run_assertions(transactions_clean, transactions_cancelled, snapshots_labels)
    print("      All assertions passed.")

    print(f"[5/5] Writing processed outputs and reports to: {args.out_dir}")
    transactions_clean.to_parquet(
        args.out_dir / "transactions_clean.parquet", index=False
    )
    transactions_cancelled.to_parquet(
        args.out_dir / "transactions_cancelled.parquet", index=False
    )
    snapshots_labels.to_parquet(
        args.out_dir / "snapshots_labels.parquet", index=False
    )

    filtering_df = pd.DataFrame(filtering_log)
    filtering_df.to_csv(args.out_dir / "filtering_log.csv", index=False)
    monthly_stats_df.to_csv(args.out_dir / "monthly_snapshot_stats.csv", index=False)

    summary_df, summary_meta = build_summary_stats(
        transactions_clean, transactions_cancelled, snapshots_labels
    )
    summary_df.to_csv(args.out_dir / "summary_stats.csv", index=False)

    report = {
        "config": {
            "first_snapshot_date": FIRST_SNAPSHOT_DATE,
            "last_snapshot_date": LAST_SNAPSHOT_DATE,
            "horizon_days": HORIZON_DAYS,
            "keep_all_countries": True,
            "separate_cancellations": True,
            "train_test_split_applied": False,
            "non_product_codes_removed": sorted(NON_PRODUCT_CODES),
        },
        "audit_details": audit_details,
        "filtering_log": filtering_log,
        "summary": summary_meta,
    }
    with open(args.out_dir / "preprocessing_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n=== Filtering Log ===")
    print(filtering_df[["step", "rows", "rows_removed", "unique_invoices", "unique_customers"]].to_string(index=False))
    print("\n=== Snapshot Panel Summary ===")
    sp = summary_meta["snapshot_panel"]
    print(
        f"Total rows: {sp['total_rows']:,} | Unique customers: {sp['unique_customers']:,} | "
        f"Snapshots: {sp['num_snapshots']} ({sp['first_snapshot_date']} to {sp['last_snapshot_date']}) | "
        f"Positive rate: {sp['positive_rate']:.2%} ({sp['positive_count']:,} / {sp['total_rows']:,})"
    )
    print("\nDone.")


if __name__ == "__main__":
    main()
