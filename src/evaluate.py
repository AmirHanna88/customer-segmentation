"""رسوم اختيار k وتقييم المجموعات: elbow، silhouette، PCA، وبروفايل كل مجموعة.

التشغيل (بعد src.segmentation):
    python -m src.evaluate
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "reports" / "figures"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    metrics = json.loads((REPORTS_DIR / "metrics.json").read_text(encoding="utf-8"))
    search = pd.DataFrame(metrics["k_search"])
    chosen_k = metrics["chosen_k"]

    fig, ax1 = plt.subplots(figsize=(8, 4))
    ax1.plot(search["k"], search["inertia"], marker="o", color="#4C72B0", label="inertia")
    ax1.set_xlabel("k (number of clusters)")
    ax1.set_ylabel("Inertia", color="#4C72B0")
    ax2 = ax1.twinx()
    ax2.plot(search["k"], search["silhouette"], marker="s", color="#C44E52", label="silhouette")
    ax2.set_ylabel("Silhouette score", color="#C44E52")
    ax1.axvline(chosen_k, color="grey", linestyle="--", linewidth=1)
    ax1.set_title(f"Elbow and silhouette over k (chosen k = {chosen_k})")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "elbow_silhouette.png", dpi=150)
    plt.close(fig)

    bundle = joblib.load(MODELS_DIR / "segmentation.joblib")
    rfm = pd.read_csv(REPORTS_DIR / "rfm_segments.csv")
    coords = np.load(REPORTS_DIR / "pca_coords.npy")

    fig, ax = plt.subplots(figsize=(7, 6))
    scatter = ax.scatter(coords[:, 0], coords[:, 1], c=rfm["Cluster"], cmap="viridis", s=12, alpha=0.7)
    ax.set_title("Customer segments in PCA space")
    ax.set_xlabel(f"PC1 ({metrics['pca_explained_variance'][0]:.1%} of variance)")
    ax.set_ylabel(f"PC2 ({metrics['pca_explained_variance'][1]:.1%} of variance)")
    legend = ax.legend(*scatter.legend_elements(), title="Cluster", loc="best")
    ax.add_artist(legend)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "pca_clusters.png", dpi=150)
    plt.close(fig)

    profile = pd.read_csv(REPORTS_DIR / "cluster_profile.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    sns.barplot(data=profile, x="segment", y="avg_monetary", ax=axes[0], color="#4C72B0")
    axes[0].set_title("Average monetary value by segment")
    axes[0].set_ylabel("Avg revenue per customer (GBP)")
    axes[0].tick_params(axis="x", rotation=20)
    sns.barplot(data=profile, x="segment", y="revenue_share", ax=axes[1], color="#55A868")
    axes[1].set_title("Share of total revenue by segment")
    axes[1].set_ylabel("Revenue share")
    axes[1].tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "segment_profiles.png", dpi=150)
    plt.close(fig)

    print(profile.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
