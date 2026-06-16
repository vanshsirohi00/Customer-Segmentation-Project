"""
Customer Segmentation using K-Means Clustering (RFM Analysis)
=============================================================
Segments customers based on:
  - Recency   : days since last purchase
  - Frequency : number of purchases
  - Monetary  : total spend

Usage:
    python src/segmentation.py --data data/customers.csv --clusters 4
"""

import argparse
import os
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from datetime import datetime, timedelta

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 1. Synthetic data generator (for demo / testing)
# ─────────────────────────────────────────────

def generate_sample_data(n=1000, seed=42):
    """Generate realistic synthetic transactional data."""
    rng = np.random.default_rng(seed)
    today = datetime(2024, 12, 31)

    records = []
    customer_ids = [f"C{str(i).zfill(5)}" for i in range(1, n + 1)]

    for cid in customer_ids:
        group = rng.choice(["champion", "loyalist", "potential", "at_risk"],
                           p=[0.25, 0.22, 0.34, 0.19])

        if group == "champion":
            freq = int(rng.integers(8, 20))
            spend_mu, spend_sig = 200, 50
            recency_days = int(rng.integers(1, 10))
        elif group == "loyalist":
            freq = int(rng.integers(4, 10))
            spend_mu, spend_sig = 130, 40
            recency_days = int(rng.integers(5, 20))
        elif group == "potential":
            freq = int(rng.integers(1, 5))
            spend_mu, spend_sig = 80, 30
            recency_days = int(rng.integers(10, 40))
        else:  # at_risk
            freq = int(rng.integers(1, 3))
            spend_mu, spend_sig = 55, 25
            recency_days = int(rng.integers(40, 180))

        last_purchase = today - timedelta(days=recency_days)
        age = int(rng.integers(18, 70))
        gender = rng.choice(["M", "F", "Other"], p=[0.47, 0.49, 0.04])
        channel = rng.choice(["App", "Website", "Email", "In-store"],
                             p=[0.35, 0.35, 0.20, 0.10])

        for _ in range(freq):
            order_date = last_purchase - timedelta(days=int(rng.integers(0, 365)))
            order_value = max(10, rng.normal(spend_mu, spend_sig))
            records.append({
                "customer_id": cid,
                "order_date": order_date.strftime("%Y-%m-%d"),
                "order_value": round(order_value, 2),
                "age": age,
                "gender": gender,
                "channel": channel,
            })

    df = pd.DataFrame(records)
    df["order_date"] = pd.to_datetime(df["order_date"])
    return df


# ─────────────────────────────────────────────
# 2. RFM Feature Engineering
# ─────────────────────────────────────────────

def build_rfm(df, snapshot_date=None):
    """
    Compute RFM features from transactional data.

    Parameters
    ----------
    df : DataFrame with columns [customer_id, order_date, order_value]
    snapshot_date : reference date (defaults to max order_date + 1 day)

    Returns
    -------
    rfm : DataFrame indexed by customer_id with columns [Recency, Frequency, Monetary]
    """
    if snapshot_date is None:
        snapshot_date = df["order_date"].max() + timedelta(days=1)

    rfm = df.groupby("customer_id").agg(
        Recency=("order_date", lambda x: (snapshot_date - x.max()).days),
        Frequency=("order_id" if "order_id" in df.columns else "order_value", "count"),
        Monetary=("order_value", "sum"),
    ).reset_index()

    # Merge demographic info (first-row per customer)
    demo_cols = [c for c in ["age", "gender", "channel"] if c in df.columns]
    if demo_cols:
        demo = df.groupby("customer_id")[demo_cols].first().reset_index()
        rfm = rfm.merge(demo, on="customer_id", how="left")

    return rfm


# ─────────────────────────────────────────────
# 3. Elbow + Silhouette Selection
# ─────────────────────────────────────────────

def find_optimal_k(X_scaled, k_range=range(2, 9), output_dir="outputs"):
    """Plot elbow curve and silhouette scores to aid k selection."""
    inertias, sil_scores = [], []

    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        sil_scores.append(silhouette_score(X_scaled, labels))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(list(k_range), inertias, "o-", color="#534AB7", linewidth=2)
    axes[0].set_title("Elbow Curve (Inertia)", fontsize=13)
    axes[0].set_xlabel("Number of clusters (k)")
    axes[0].set_ylabel("Inertia")
    axes[0].grid(alpha=0.3)

    axes[1].plot(list(k_range), sil_scores, "s-", color="#0F6E56", linewidth=2)
    axes[1].set_title("Silhouette Score", fontsize=13)
    axes[1].set_xlabel("Number of clusters (k)")
    axes[1].set_ylabel("Score (higher = better)")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "elbow_silhouette.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✔ Saved: {path}")

    best_k = list(k_range)[np.argmax(sil_scores)]
    print(f"  ✔ Best k by silhouette: {best_k}  (score={max(sil_scores):.3f})")
    return best_k


# ─────────────────────────────────────────────
# 4. Clustering
# ─────────────────────────────────────────────

SEGMENT_NAMES = {
    0: "Champions",
    1: "Loyalists",
    2: "Potential",
    3: "At Risk",
}

SEGMENT_COLORS = {
    "Champions": "#534AB7",
    "Loyalists": "#0F6E56",
    "Potential":  "#BA7517",
    "At Risk":    "#A32D2D",
}


def name_segments(rfm):
    """
    Label clusters by their RFM profile:
    - Champions   : low recency, high frequency, high monetary
    - Loyalists   : moderate recency, good frequency
    - Potential   : moderate recency, low frequency
    - At Risk     : high recency (long ago), low activity
    """
    profile = rfm.groupby("Cluster")[["Recency", "Frequency", "Monetary"]].mean()
    profile["Score"] = (
        -profile["Recency"] +          # lower recency = better
        profile["Frequency"] * 10 +
        profile["Monetary"] / 20
    )
    rank = profile["Score"].rank(ascending=False).astype(int)
    name_map = {cluster: list(SEGMENT_NAMES.values())[r - 1]
                for cluster, r in rank.items()}
    rfm["Segment"] = rfm["Cluster"].map(name_map)
    return rfm


def run_clustering(rfm, n_clusters=4):
    """Scale RFM features and fit KMeans."""
    features = ["Recency", "Frequency", "Monetary"]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(rfm[features])

    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    rfm["Cluster"] = km.fit_predict(X_scaled)
    rfm = name_segments(rfm)

    sil = silhouette_score(X_scaled, rfm["Cluster"])
    print(f"  ✔ Silhouette score: {sil:.3f}")
    return rfm, scaler, km, X_scaled


# ─────────────────────────────────────────────
# 5. Visualizations
# ─────────────────────────────────────────────

def plot_rfm_scatter(rfm, output_dir="outputs"):
    """2-D scatter: Recency vs Monetary, sized by Frequency."""
    fig, ax = plt.subplots(figsize=(9, 6))

    for seg, grp in rfm.groupby("Segment"):
        ax.scatter(
            grp["Recency"], grp["Monetary"],
            s=grp["Frequency"] * 8,
            color=SEGMENT_COLORS.get(seg, "#888"),
            alpha=0.55, label=seg, edgecolors="white", linewidths=0.4
        )

    ax.set_xlabel("Recency (days since last purchase)", fontsize=11)
    ax.set_ylabel("Monetary (total spend, $)", fontsize=11)
    ax.set_title("Customer Segments — RFM Scatter\n(bubble size = purchase frequency)",
                 fontsize=13, pad=12)
    ax.legend(title="Segment", fontsize=10)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    path = os.path.join(output_dir, "rfm_scatter.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✔ Saved: {path}")


def plot_segment_summary(rfm, output_dir="outputs"):
    """Bar charts: count, avg AOV, avg frequency per segment."""
    summary = rfm.groupby("Segment").agg(
        Count=("customer_id", "count"),
        Avg_AOV=("Monetary", "mean"),
        Avg_Freq=("Frequency", "mean"),
        Avg_Recency=("Recency", "mean"),
    ).reindex(["Champions", "Loyalists", "Potential", "At Risk"])

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    segs = summary.index.tolist()
    colors = [SEGMENT_COLORS[s] for s in segs]

    for ax, (col, title, ylabel) in zip(axes, [
        ("Count",     "Segment Size",           "Customers"),
        ("Avg_AOV",   "Avg Total Spend ($)",     "$ Spend"),
        ("Avg_Freq",  "Avg Purchase Frequency",  "Purchases"),
    ]):
        bars = ax.bar(segs, summary[col], color=colors, width=0.55, edgecolor="white")
        ax.set_title(title, fontsize=12, pad=8)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_xticklabels(segs, rotation=20, ha="right", fontsize=9)
        ax.grid(axis="y", alpha=0.3)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + h * 0.02,
                    f"{h:,.0f}", ha="center", va="bottom", fontsize=9)

    plt.suptitle("Segment Characteristics", fontsize=14, y=1.01)
    plt.tight_layout()
    path = os.path.join(output_dir, "segment_summary.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✔ Saved: {path}")


def plot_rfm_heatmap(rfm, output_dir="outputs"):
    """Heatmap of normalised RFM means per segment."""
    profile = rfm.groupby("Segment")[["Recency", "Frequency", "Monetary"]].mean()
    profile = profile.reindex(["Champions", "Loyalists", "Potential", "At Risk"])

    norm = (profile - profile.min()) / (profile.max() - profile.min())
    norm["Recency"] = 1 - norm["Recency"]   # lower recency = better → invert

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.heatmap(norm, annot=profile.round(1), fmt="g",
                cmap="RdYlGn", linewidths=0.5,
                cbar_kws={"label": "Normalised score (higher = better)"},
                ax=ax)
    ax.set_title("RFM Profile Heatmap by Segment", fontsize=13, pad=10)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)

    plt.tight_layout()
    path = os.path.join(output_dir, "rfm_heatmap.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✔ Saved: {path}")


def plot_demographics(rfm, output_dir="outputs"):
    """Channel and gender distribution per segment (if columns present)."""
    if "channel" not in rfm.columns:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    segs = ["Champions", "Loyalists", "Potential", "At Risk"]

    # Channel preference
    ch_pivot = pd.crosstab(rfm["Segment"], rfm["channel"], normalize="index") * 100
    ch_pivot = ch_pivot.reindex(segs)
    ch_pivot.plot(kind="barh", stacked=True, ax=axes[0],
                  colormap="tab10", edgecolor="white", linewidth=0.4)
    axes[0].set_title("Channel Preference by Segment (%)", fontsize=12)
    axes[0].set_xlabel("% of segment")
    axes[0].set_ylabel("")
    axes[0].legend(title="Channel", fontsize=9, loc="lower right")

    # Gender mix
    if "gender" in rfm.columns:
        gd_pivot = pd.crosstab(rfm["Segment"], rfm["gender"], normalize="index") * 100
        gd_pivot = gd_pivot.reindex(segs)
        gd_pivot.plot(kind="barh", stacked=True, ax=axes[1],
                      colormap="Pastel1", edgecolor="white", linewidth=0.4)
        axes[1].set_title("Gender Mix by Segment (%)", fontsize=12)
        axes[1].set_xlabel("% of segment")
        axes[1].set_ylabel("")
        axes[1].legend(title="Gender", fontsize=9, loc="lower right")

    plt.tight_layout()
    path = os.path.join(output_dir, "demographics.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✔ Saved: {path}")


# ─────────────────────────────────────────────
# 6. Reporting
# ─────────────────────────────────────────────

def print_report(rfm):
    """Print a concise text summary to stdout."""
    total = len(rfm)
    print("\n" + "═" * 52)
    print("  CUSTOMER SEGMENTATION REPORT")
    print("═" * 52)
    for seg in ["Champions", "Loyalists", "Potential", "At Risk"]:
        grp = rfm[rfm["Segment"] == seg]
        if grp.empty:
            continue
        pct = len(grp) / total * 100
        print(f"\n  {seg}  ({len(grp):,} customers — {pct:.1f}%)")
        print(f"    Avg recency  : {grp['Recency'].mean():.0f} days")
        print(f"    Avg frequency: {grp['Frequency'].mean():.1f} purchases")
        print(f"    Avg spend    : ${grp['Monetary'].mean():,.0f}")
    print("\n" + "═" * 52 + "\n")


# ─────────────────────────────────────────────
# 7. Main pipeline
# ─────────────────────────────────────────────

def main(data_path=None, n_clusters=4, output_dir="outputs", auto_k=False):
    os.makedirs(output_dir, exist_ok=True)

    # ── Load or generate data
    if data_path and os.path.exists(data_path):
        print(f"\n[1/5] Loading data from {data_path} …")
        df = pd.read_csv(data_path, parse_dates=["order_date"])
    else:
        print("\n[1/5] No data file found — generating synthetic data …")
        df = generate_sample_data(n=1200)
        sample_path = os.path.join("data", "customers_sample.csv")
        os.makedirs("data", exist_ok=True)
        df.to_csv(sample_path, index=False)
        print(f"  ✔ Sample data saved to {sample_path}")

    print(f"  ✔ {len(df):,} transactions | {df['customer_id'].nunique():,} customers")

    # ── Build RFM
    print("\n[2/5] Building RFM features …")
    rfm = build_rfm(df)
    print(f"  ✔ RFM shape: {rfm.shape}")

    # ── Optional k selection
    features = ["Recency", "Frequency", "Monetary"]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(rfm[features])

    if auto_k:
        print("\n[3/5] Finding optimal k …")
        n_clusters = find_optimal_k(X_scaled, output_dir=output_dir)
    else:
        print(f"\n[3/5] Using k={n_clusters} (pass --auto-k to search automatically)")

    # ── Cluster
    print("\n[4/5] Clustering …")
    rfm, scaler, km, X_scaled = run_clustering(rfm, n_clusters=n_clusters)

    # ── Export labelled data
    out_csv = os.path.join(output_dir, "segmented_customers.csv")
    rfm.to_csv(out_csv, index=False)
    print(f"  ✔ Segmented data saved to {out_csv}")

    # ── Visualise
    print("\n[5/5] Generating visualisations …")
    plot_rfm_scatter(rfm, output_dir)
    plot_segment_summary(rfm, output_dir)
    plot_rfm_heatmap(rfm, output_dir)
    plot_demographics(rfm, output_dir)

    # ── Console report
    print_report(rfm)
    print(f"All outputs saved to ./{output_dir}/\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Customer Segmentation — RFM + KMeans")
    parser.add_argument("--data",      default=None,  help="Path to CSV (customer_id, order_date, order_value)")
    parser.add_argument("--clusters",  type=int, default=4, help="Number of segments (default 4)")
    parser.add_argument("--output",    default="outputs", help="Output directory")
    parser.add_argument("--auto-k",    action="store_true", help="Auto-select k via silhouette score")
    args = parser.parse_args()

    main(data_path=args.data, n_clusters=args.clusters,
         output_dir=args.output, auto_k=args.auto_k)
