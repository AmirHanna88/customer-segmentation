"""تقسيم العملاء بـ K-Means على مؤشرات RFM، مع اختيار عدد المجموعات وتقييمه.

التشغيل:
    python -m src.segmentation
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.data import build_rfm, clean, load_raw

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
RANDOM_STATE = 42
K_RANGE = range(2, 11)


def scale_features(rfm: pd.DataFrame) -> tuple[np.ndarray, StandardScaler, list[str]]:
    """الـ Frequency والـ Monetary ليهم ذيل طويل، فالـ log1p قبل الـ scaling."""
    features = ["Recency", "Frequency", "Monetary"]
    X = rfm[features].copy()
    X["Frequency"] = np.log1p(X["Frequency"])
    X["Monetary"] = np.log1p(X["Monetary"])
    scaler = StandardScaler()
    return scaler.fit_transform(X), scaler, features


def choose_k(X_scaled: np.ndarray) -> tuple[int, list[dict]]:
    """اختيار k بـ silhouette score، مع تسجيل الـ inertia للـ elbow."""
    results = []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = km.fit_predict(X_scaled)
        results.append(
            {
                "k": k,
                "inertia": float(km.inertia_),
                "silhouette": float(silhouette_score(X_scaled, labels)),
            }
        )
    best = max(results, key=lambda r: r["silhouette"])
    return best["k"], results


def label_segments(profile: pd.DataFrame) -> dict[int, str]:
    """تسمية بيزنس لكل مجموعة بناءً على ترتيبها في R و F و M (قواعد موثقة، مش تخمين)."""
    ranks = profile[["Recency", "Frequency", "Monetary"]].rank(ascending=True)
    # Recency: الأقل أفضل، فالـ rank 1 = الأحدث شراءً
    labels = {}
    for cluster, row in ranks.iterrows():
        r, f, m = row["Recency"], row["Frequency"], row["Monetary"]
        if f >= 3 and m >= 3 and r <= 2:
            labels[cluster] = "Champions"
        elif f >= 2.5 and m >= 2.5:
            labels[cluster] = "Loyal"
        elif r >= 3 and f <= 2:
            labels[cluster] = "At risk"
        elif r <= 2 and f <= 2:
            labels[cluster] = "New / low value"
        else:
            labels[cluster] = "Needs attention"
    return labels


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    raw = load_raw()
    df = clean(raw)
    rfm = build_rfm(df)
    print(f"source: {raw.attrs.get('source_path')}")
    print(f"rows: {raw.shape[0]} -> clean {len(df)} | customers: {len(rfm)}")

    X_scaled, scaler, features = scale_features(rfm)
    k, k_results = choose_k(X_scaled)
    print("chosen k:", k)

    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    rfm["Cluster"] = km.fit_predict(X_scaled)

    profile = (
        rfm.groupby("Cluster")
        .agg(
            customers=("CustomerID", "size"),
            avg_recency=("Recency", "mean"),
            avg_frequency=("Frequency", "mean"),
            avg_monetary=("Monetary", "mean"),
            revenue=("Monetary", "sum"),
        )
        .reset_index()
    )
    profile["revenue_share"] = profile["revenue"] / profile["revenue"].sum()
    profile["customer_share"] = profile["customers"] / profile["customers"].sum()

    labels = label_segments(profile.set_index("Cluster")[["avg_recency", "avg_frequency", "avg_monetary"]]
                            .rename(columns={"avg_recency": "Recency", "avg_frequency": "Frequency", "avg_monetary": "Monetary"}))
    profile["segment"] = profile["Cluster"].map(labels)
    profile = profile.sort_values("revenue", ascending=False)
    profile.round(3).to_csv(REPORTS_DIR / "cluster_profile.csv", index=False)

    rfm["Segment"] = rfm["Cluster"].map(labels)
    rfm.round(2).to_csv(REPORTS_DIR / "rfm_segments.csv", index=False)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X_scaled)

    metrics = {
        "source_path": raw.attrs.get("source_path"),
        "rows_raw": int(raw.shape[0]),
        "rows_clean": int(len(df)),
        "customers": int(len(rfm)),
        "dropped_missing_customer_id": int(df.attrs["dropped_missing_customer_id"]),
        "dropped_returns_or_zero_price": int(df.attrs["dropped_returns_or_zero_price"]),
        "snapshot_date": rfm.attrs.get("snapshot_date"),
        "chosen_k": int(k),
        "selection_rule": "highest silhouette score over k = 2..10",
        "silhouette_at_k": float([r["silhouette"] for r in k_results if r["k"] == k][0]),
        "k_search": k_results,
        "pca_explained_variance": [float(v) for v in pca.explained_variance_ratio_],
        "segments": profile[["segment", "customers", "customer_share", "avg_recency", "avg_frequency", "avg_monetary", "revenue_share"]]
        .round(3)
        .to_dict(orient="records"),
    }
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    joblib.dump({"kmeans": km, "scaler": scaler, "features": features, "labels": labels, "pca": pca},
                MODELS_DIR / "segmentation.joblib")
    np.save(REPORTS_DIR / "pca_coords.npy", coords)

    print(profile.round(2).to_string(index=False))
    print("silhouette at k:", round(metrics["silhouette_at_k"], 4))


if __name__ == "__main__":
    main()
