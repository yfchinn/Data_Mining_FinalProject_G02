"""EFA：只用 train 快照分析特徵與 30 天回購的關係，輸出表格與圖。"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from sklearn.metrics import mutual_info_score

FEATURES = ["recency_days", "frequency", "monetary", "tenure_days", "avg_order_value",
            "avg_gap_days", "orders_30d", "orders_90d", "spend_90d", "n_distinct_skus",
            "return_invoices", "return_ratio", "is_uk"]
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 200})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, default=Path("data/features/snapshot_features.parquet"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/efa"))
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(a.features)
    tr = df[df["split"] == "train"].copy()
    y = tr["repurchase_30d"]

    # 1. 單一特徵的分離度（AUC，方向自動對齊）與正負例中位數
    rows = []
    for c in FEATURES:
        x = tr[c]
        m = x.notna()
        auc = roc_auc_score(y[m], x[m])
        rows.append({"feature": c, "auc": round(max(auc, 1 - auc), 4),
                     "direction": "higher → repurchase" if auc >= 0.5 else "lower → repurchase",
                     "median_pos": round(x[y == 1].median(), 2),
                     "median_neg": round(x[y == 0].median(), 2),
                     "missing_pct": round((~m).mean() * 100, 2)})
    sep = pd.DataFrame(rows)
    # Mutual information（train only）：每個特徵依 10 分位數分箱（同值不拆開），缺值自成一箱。
    # 不用 sklearn 的 kNN 估計，因為它在大量重複值（整數次數、補值）時會高估。
    def binned(x):
        b = pd.qcut(x, 10, labels=False, duplicates="drop") if x.nunique() > 10 else x
        return b.astype("float").fillna(-1)
    sep["mutual_info"] = [round(mutual_info_score(y, binned(tr[c])), 4) for c in FEATURES]
    sep["spearman_r_with_target"] = [round(tr[c].corr(y, method="spearman"), 4) for c in FEATURES]
    sep = sep.sort_values("mutual_info", ascending=False)
    sep.to_csv(a.out_dir / "feature_separation.csv", index=False)

    # 2. Spearman 相關
    corr = tr[FEATURES].corr(method="spearman").round(2)
    corr.to_csv(a.out_dir / "feature_spearman.csv")
    high = [(i, j, corr.loc[i, j]) for k, i in enumerate(FEATURES) for j in FEATURES[k + 1:]
            if abs(corr.loc[i, j]) >= 0.7]

    # 3. 依 recency / frequency 分組的回購率
    rb = pd.cut(tr["recency_days"], [0, 30, 60, 90, 180, 365, 1e9],
                labels=["≤30", "31–60", "61–90", "91–180", "181–365", ">365"])
    rec = tr.groupby(rb, observed=True)["repurchase_30d"].agg(["mean", "size"])
    fb = pd.cut(tr["frequency"], [0, 1, 2, 4, 9, 1e9], labels=["1", "2", "3–4", "5–9", "≥10"])
    freq = tr.groupby(fb, observed=True)["repurchase_30d"].agg(["mean", "size"])

    # 4. 每月回購率（全部 23 份，標出切分）
    by_month = tr.groupby("snapshot_month")["repurchase_30d"].mean()

    # ---------------- 圖 ----------------
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    s = sep.sort_values("auc")
    ax.barh(s["feature"], s["auc"] - 0.5, left=0.5, color=BLUE, height=0.6)
    for yv, v in enumerate(s["auc"]):
        ax.text(v + 0.004, yv, f"{v:.3f}", va="center", fontsize=8, color=INK)
    ax.axvline(0.5, color=MUTED, lw=1)
    ax.set_xlim(0.5, max(s["auc"]) + 0.05)
    ax.set_xlabel("Single-feature AUC (train snapshots)")
    ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(a.out_dir / "fig_feature_auc.png"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for ax, t, title in [(axes[0], rec, "Days since last purchase"),
                         (axes[1], freq, "Past orders")]:
        ax.bar(t.index.astype(str), t["mean"] * 100, color=BLUE, width=0.6)
        for xv, v in enumerate(t["mean"] * 100):
            ax.text(xv, v + 1, f"{v:.0f}%", ha="center", fontsize=8, color=INK)
        ax.set_xlabel(title); ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
    axes[0].set_ylabel("30-day repurchase rate (%)")
    fig.tight_layout(); fig.savefig(a.out_dir / "fig_rate_by_recency_frequency.png"); plt.close(fig)


    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(FEATURES)), FEATURES, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(FEATURES)), FEATURES, fontsize=7)
    for i in range(len(FEATURES)):
        for j in range(len(FEATURES)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=5.5,
                    color="white" if abs(corr.values[i, j]) > 0.6 else INK)
    fig.colorbar(im, fraction=0.046, pad=0.04, label="Spearman ρ")
    ax.spines[:].set_visible(False)
    fig.tight_layout(); fig.savefig(a.out_dir / "fig_spearman.png"); plt.close(fig)

    # 報告用三格圖（全部只用 train）
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.0), gridspec_kw={"width_ratios": [1.15, 1, 1.25]})
    for ax, t, title in [(axes[0], rec, "(a) Rate by days since last purchase"),
                         (axes[1], freq, "(b) Rate by number of past orders")]:
        vals = t["mean"] * 100
        ax.bar(t.index.astype(str), vals, color=BLUE, width=0.62)
        for xv, v in enumerate(vals):
            ax.text(xv, v + 1, f"{v:.0f}%", ha="center", fontsize=8, color=INK)
        ax.set_title(title, fontsize=9.5, loc="left", color=INK)
        ax.set_ylim(0, max(vals) * 1.18); ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
        ax.tick_params(axis="x", labelsize=8)
    axes[0].set_ylabel("30-day repurchase rate (%)")
    mm = sep.sort_values("mutual_info")
    axes[2].barh(mm["feature"], mm["mutual_info"], color=BLUE, height=0.62)
    for yv, v in enumerate(mm["mutual_info"]):
        axes[2].text(v + mm["mutual_info"].max() * 0.02, yv, f"{v:.3f}", va="center", fontsize=7, color=INK)
    axes[2].set_xlim(0, mm["mutual_info"].max() * 1.25)
    axes[2].set_title("(c) Mutual information with repurchase", fontsize=9.5, loc="left", color=INK)
    axes[2].tick_params(axis="y", labelsize=7.5); axes[2].tick_params(axis="x", labelsize=7.5)
    axes[2].grid(axis="x", color=GRID); axes[2].set_axisbelow(True)
    fig.tight_layout(); fig.savefig(a.out_dir / "fig_efa_report.png"); plt.close(fig)

    # 只用 train 的每月回購率（取代報告中含 valid/test 的版本）
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    mt = tr.groupby("snapshot_date")["repurchase_30d"].mean() * 100
    ax.plot(mt.index, mt.values, color=BLUE, lw=2, marker="o", ms=4)
    ax.set_ylabel("30-day repurchase rate (%)"); ax.set_xlabel("Snapshot date (train only)")
    ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(a.out_dir / "fig_monthly_rate_train.png"); plt.close(fig)

    summary = {
        "train_rows": int(len(tr)), "train_snapshots": int(tr["snapshot_date"].nunique()),
        "train_pos_rate": round(float(y.mean()), 4),
        "separation": sep.to_dict("records"),
        "rate_by_recency": {str(k): {"rate": round(v["mean"], 4), "n": int(v["size"])} for k, v in rec.iterrows()},
        "rate_by_frequency": {str(k): {"rate": round(v["mean"], 4), "n": int(v["size"])} for k, v in freq.iterrows()},
        "rate_by_calendar_month_train": {int(k): round(v, 4) for k, v in by_month.items()},
        "high_correlation_pairs_abs_ge_0.7": [(i, j, float(v)) for i, j, v in high],
    }
    (a.out_dir / "efa_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
