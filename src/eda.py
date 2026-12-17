"""رسوم EDA لبيانات المبيعات.

التشغيل:
    python -m src.eda
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.data import build_rfm, clean, load_raw

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "reports" / "figures"


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    df = clean(load_raw())
    df["Month"] = df["InvoiceDate"].dt.to_period("M").dt.to_timestamp()

    monthly = df.groupby("Month")["Revenue"].sum()
    fig, ax = plt.subplots(figsize=(8, 4))
    monthly.plot(ax=ax, marker="o", color="#4C72B0")
    ax.set_title("Monthly revenue")
    ax.set_ylabel("Revenue (GBP)")
    ax.set_xlabel("")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "monthly_revenue.png", dpi=150)
    plt.close(fig)

    countries = df.groupby("Country")["Revenue"].sum().sort_values(ascending=False).head(10)
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(x=countries.values, y=countries.index, ax=ax, color="#4C72B0")
    ax.set_title("Top 10 countries by revenue")
    ax.set_xlabel("Revenue (GBP)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "top_countries.png", dpi=150)
    plt.close(fig)

    order_values = df.groupby("InvoiceNo")["Revenue"].sum()
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(order_values, bins=60, ax=ax, color="#55A868")
    ax.set_xlim(0, order_values.quantile(0.98))
    ax.set_title("Order value distribution (98th percentile cut)")
    ax.set_xlabel("Order value (GBP)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "order_value_distribution.png", dpi=150)
    plt.close(fig)

    rfm = build_rfm(df)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, col in zip(axes, ["Recency", "Frequency", "Monetary"]):
        sns.histplot(rfm[col], bins=40, ax=ax, color="#4C72B0")
        ax.set_title(col)
        ax.set_xlabel("")
    fig.suptitle("RFM distributions: Frequency and Monetary have long tails")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "rfm_distributions.png", dpi=150)
    plt.close(fig)

    print("saved figures to", FIG_DIR)


if __name__ == "__main__":
    main()
