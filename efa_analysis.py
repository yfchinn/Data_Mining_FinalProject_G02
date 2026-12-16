"""
§4 EFA（報告版）：用組員 build_features.py --proposed 的輸出，只看 train 快照。
比較最終 LightGBM 的 11 個特徵與被捨棄的候選特徵。
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from sklearn.metrics import mutual_info_score

MODEL = ["recency_days", "frequency", "monetary", "median_gap_days", "recency_over_median_gap",
         "orders_30d", "orders_60d", "orders_90d", "spend_30d", "spend_60d", "spend_90d"]
DROPPED = ["orders_30d_change", "spend_30d_change", "avg_order_value", "n_distinct_skus",
           "return_invoices", "return_ratio", "tenure_days", "is_uk"]
BLUE, GRAY, INK, MUTED, GRID = "#257de0", "#a8a8a8", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 7.5, "font.family": "DejaVu Sans", "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 200})


def binned(s):
    b = pd.qcut(s, 10, labels=False, duplicates="drop") if s.nunique() > 10 else s
    return b.astype(float).fillna(-1)          # 缺值自成一箱


def bar(ax, labels, rates, title, xlabel, colors=None):
    vals = np.asarray(rates) * 100
    ax.bar(labels, vals, color=colors or BLUE, width=0.62)
    for x, v in enumerate(vals):
        ax.text(x, v + 1, f"{v:.0f}%", ha="center", fontsize=5.6, color=INK)
    ax.set_title(title, fontsize=7, loc="left", color=INK, pad=3)
    ax.set_xlabel(xlabel, fontsize=6, labelpad=1.5)
    ax.set_ylim(0, 45); ax.set_yticks([0, 10, 20, 30, 40])
    ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
    ax.tick_params(axis="x", labelsize=5.0, length=2, pad=1.5)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="y", labelsize=5.6, length=2, pad=1.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, default=Path("data/features/snapshot_features_proposed.parquet"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/efa"))
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(a.features)
    tr = df[df["split"] == "train"].copy()
    y = tr["repurchase_30d"]

    feats = MODEL + DROPPED
    stats = pd.DataFrame({
        "feature": feats,
        "in_final_model": [f in MODEL for f in feats],
        "mutual_info": [round(mutual_info_score(y, binned(tr[f])), 4) for f in feats],
        "spearman_with_target": [round(tr[f].corr(y, method="spearman"), 3) for f in feats],
        "missing_pct": [round(tr[f].isna().mean() * 100, 1) for f in feats],
    }).sort_values("mutual_info", ascending=False)
    stats.to_csv(a.out_dir / "feature_mi.csv", index=False)
    corr = tr[feats].corr(method="spearman").round(2)
    corr.to_csv(a.out_dir / "feature_spearman.csv")

    # (a) recency 分組
    rb = pd.cut(tr["recency_days"], [0, 30, 60, 90, 180, 365, 1e9],
                labels=["≤30", "31–60", "61–90", "91–180", "181–365", ">365"])
    rec = tr.groupby(rb, observed=True)["repurchase_30d"].agg(["mean", "size", "sum"])
    # (b) recency / median gap 分組（只有一個購買日者另列）
    ratio = tr["recency_over_median_gap"]
    rq = pd.cut(ratio, [0, 0.5, 1, 2, 4, np.inf], labels=["<0.5", "0.5–1", "1–2", "2–4", ">4"])
    rr = tr.groupby(rq, observed=True)["repurchase_30d"].agg(["mean", "size"])
    single = tr.loc[ratio.isna(), "repurchase_30d"]

    fig, axes = plt.subplots(1, 4, figsize=(6.5, 2.15), gridspec_kw={"width_ratios": [1.05, 0.95, 0.85, 0.95]}, layout="constrained")
    bar(axes[0], rec.index.astype(str), rec["mean"], "(a) Days since last order", "Days")
    bar(axes[1], list(rr.index.astype(str)) + ["one day"], list(rr["mean"]) + [single.mean()],
        "(b) Recency / median gap", "Ratio (gray: one day)",
        colors=[BLUE] * len(rr) + [GRAY])
    axes[0].set_ylabel("Repurchase rate (%)", fontsize=6, labelpad=2)
    s = stats.sort_values("mutual_info")
    axes[2].barh(s["feature"], s["mutual_info"], height=0.7,
                 color=[BLUE if m else GRAY for m in s["in_final_model"]])
    for yv, v in enumerate(s["mutual_info"]):
        axes[2].text(v + 0.001, yv, f"{v:.3f}", va="center", fontsize=4.6, color=INK)
    axes[2].set_xlim(0, s["mutual_info"].max() * 1.3)
    axes[2].set_title("(c) Mutual information", fontsize=7, loc="left", color=INK, pad=3)
    axes[2].tick_params(axis="y", labelsize=4.9, length=1.5, pad=1); axes[2].tick_params(axis="x", labelsize=5, length=2, pad=1.5)
    axes[2].grid(axis="x", color=GRID); axes[2].set_axisbelow(True)
    axes[2].legend(handles=[Patch(color=BLUE, label="kept"), Patch(color=GRAY, label="dropped")],
                   loc="lower right", fontsize=5.2, frameon=False, handlelength=1.0, borderaxespad=0.2)
    # (d) 文字提到的特徵之間的 Spearman ρ（下三角）
    hm = ["recency_days", "frequency", "monetary", "median_gap_days", "orders_90d",
          "spend_90d", "return_invoices", "return_ratio", "n_distinct_skus"]
    short = ["recency", "frequency", "monetary", "med. gap", "orders 90d",
             "spend 90d", "returns", "return ratio", "n SKUs"]
    m = corr.loc[hm, hm].values.astype(float)
    masked = np.where(np.tril(np.ones_like(m), -1) == 1, m, np.nan)
    ax = axes[3]
    im = ax.imshow(masked, cmap="RdBu_r", vmin=-1, vmax=1)
    for i in range(len(hm)):
        for j in range(i):
            v = m[i, j]
            ax.text(j, i, f"{v:.2f}".replace("0.", ".").replace("-.", "−."), ha="center", va="center",
                    fontsize=3.9, color="white" if abs(v) >= 0.6 else INK)
    ax.set_xticks(range(len(hm) - 1), short[:-1], rotation=60, ha="right", rotation_mode="anchor", fontsize=4.6)
    ax.set_yticks(range(1, len(hm)), short[1:], fontsize=4.6)
    ax.set_xlim(-0.5, len(hm) - 1.5); ax.set_ylim(len(hm) - 0.5, 0.5)
    ax.tick_params(length=1, pad=1)
    ax.spines[:].set_visible(False)
    ax.set_title("(d) Spearman ρ", fontsize=7, loc="left", color=INK, pad=3)
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.02)
    fig.savefig(a.out_dir / "fig_efa_report.pdf")              # 向量檔，放進 LaTeX 最清楚
    fig.savefig(a.out_dir / "fig_efa_report.png", dpi=300); plt.close(fig)

    dormant = tr[tr["recency_days"] > 365]
    summary = {
        "train_rows": int(len(tr)), "train_snapshots": int(tr["snapshot_date"].nunique()),
        "train_pos_rate": round(float(y.mean()), 4),
        "mi_and_spearman": stats.to_dict("records"),
        "rate_by_recency": {str(k): {"rate": round(v["mean"], 4), "n": int(v["size"]), "positives": int(v["sum"])}
                            for k, v in rec.iterrows()},
        "rate_by_recency_over_median_gap": {str(k): {"rate": round(v["mean"], 4), "n": int(v["size"])}
                                            for k, v in rr.iterrows()},
        "single_purchase_day": {"rate": round(float(single.mean()), 4), "n": int(len(single))},
        "dormant_over_365d": {"rows": int(len(dormant)), "positives": int(dormant["repurchase_30d"].sum()),
                              "share_single_order": round(float((dormant["frequency"] == 1).mean()), 4)},
        "rate_by_frequency": {str(k): round(v, 4) for k, v in tr.groupby(
            pd.cut(tr["frequency"], [0, 1, 2, 4, 9, 1e9], labels=["1", "2", "3–4", "5–9", "≥10"]),
            observed=True)["repurchase_30d"].mean().items()},
        "key_correlations": {
            "spend_90d~orders_90d": float(corr.loc["spend_90d", "orders_90d"]),
            "spend_60d~spend_90d": float(corr.loc["spend_60d", "spend_90d"]),
            "frequency~monetary": float(corr.loc["frequency", "monetary"]),
            "recency~orders_90d": float(corr.loc["recency_days", "orders_90d"]),
            "recency~frequency": float(corr.loc["recency_days", "frequency"]),
            "median_gap~recency": float(corr.loc["median_gap_days", "recency_days"]),
            "return_invoices~frequency": float(corr.loc["return_invoices", "frequency"]),
            "return_ratio~return_invoices": float(corr.loc["return_ratio", "return_invoices"]),
            "orders_30d_change~orders_30d": float(corr.loc["orders_30d_change", "orders_30d"]),
        },
    }
    (a.out_dir / "efa_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
