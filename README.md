# Customer Segmentation with RFM and K-Means

An online retailer has 4,338 identifiable customers and no idea which of them matter. This project groups them by behaviour (how recently, how often, how much they buy) and turns each group into a marketing decision.

Unsupervised learning, end to end: transaction cleaning, RFM feature engineering, K selection by silhouette, K-Means, PCA for visualisation, and a business reading of every segment.

## Problem

There is no target label. The task is to find structure: which customers behave alike, how much revenue each group carries, and what to do differently for each.

## Dataset

- **Online Retail** (UCI Machine Learning Repository, 541,909 transactions from a UK online gift retailer, December 2010 to December 2011).
- The full file is not committed (it is 23 MB and needs `openpyxl`). Fetch it once with:

```bash
python -m src.download_data
```

- `data/online_retail_sample.csv` is a 30,000-row sample so the code runs on a fresh clone without the download. All numbers in this README come from the full file.

### Cleaning

| Step | Rows |
|---|---:|
| Raw transactions | 541,909 |
| Dropped: no `CustomerID` | -135,080 |
| Dropped: returns (negative quantity) and zero prices | -8,945 |
| Clean transactions | 397,884 |
| Unique customers | 4,338 |

Rows without a customer ID cannot be attributed to anyone, so they cannot enter RFM. Negative quantities are returns and zero prices are accounting adjustments; neither describes buying behaviour.

## RFM features

Per customer, with the snapshot date set to one day after the last transaction (2011-12-10):

- **Recency** - days since the last purchase.
- **Frequency** - number of distinct invoices.
- **Monetary** - total spend in GBP.

Frequency and Monetary are heavily right-skewed, so both get `log1p` before `StandardScaler`. Without that transform K-Means collapses almost everyone into one cluster and treats the big spenders as outliers.

## Choosing k

Silhouette score over k = 2..10, with inertia recorded for the elbow:

| k | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Silhouette | 0.406 | **0.416** | 0.380 | 0.343 | 0.331 | 0.300 | 0.301 | 0.281 | 0.282 |

k = 3 wins on silhouette and matches the bend in the inertia curve. That is the model's k, chosen by rule rather than by eye.

## The segments

| Segment | Customers | Share of customers | Avg recency (days) | Avg invoices | Avg spend (GBP) | Share of revenue |
|---|---:|---:|---:|---:|---:|---:|
| **Champions** | 1,323 | 30% | 30 | 9.8 | 5,494 | **82%** |
| New / low value | 2,036 | 47% | 55 | 2.1 | 615 | 14% |
| At risk | 979 | 23% | 255 | 1.4 | 398 | 4% |

Segment names come from documented rank rules on the RFM averages (top third on frequency and monetary with recent purchases = Champions, and so on), not from eyeballing the plot. The rules live in `label_segments()` in `src/segmentation.py`.

### Marketing recommendation per segment

**Champions - 30% of customers, 82% of revenue.**
Protect the revenue, do not discount it. Early access to new stock, a loyalty tier, and service quality. A blanket discount here gives away margin on sales that would have happened anyway.

**New / low value - 47% of customers, 14% of revenue.**
This is the acquisition funnel, not a discount list. The job is a second purchase in the first month: a welcome sequence, a small first-repeat offer, and product recommendations from what they already bought. Measuring conversion to a second order matters more than revenue from this group this quarter.

**At risk - 23% of customers, 4% of revenue.**
Average 255 days since the last order. Worth one reactivation campaign with a clear reason to return, and a short exit question for the ones who do not. Keep the budget proportional: this group is a quarter of the customer base but a twentieth of the revenue.

## Figures

| File | Content |
|---|---|
| `reports/figures/monthly_revenue.png` | revenue by month |
| `reports/figures/top_countries.png` | top 10 countries by revenue |
| `reports/figures/order_value_distribution.png` | order value distribution |
| `reports/figures/rfm_distributions.png` | the three RFM distributions |
| `reports/figures/elbow_silhouette.png` | inertia and silhouette over k |
| `reports/figures/pca_clusters.png` | segments in PCA space (PC1 72%, PC2 22%) |
| `reports/figures/segment_profiles.png` | average spend and revenue share per segment |

## Repository structure

```
customer-segmentation/
├── data/
│   ├── online_retail_sample.csv   # 30k rows so a fresh clone runs
│   └── raw/                       # full file, gitignored
├── notebooks/
│   └── 01_rfm_segmentation.ipynb
├── src/
│   ├── download_data.py           # fetches the full UCI file
│   ├── data.py                    # cleaning + RFM
│   ├── segmentation.py            # scaling, k selection, K-Means, labels
│   ├── eda.py                     # business EDA figures
│   └── evaluate.py                # elbow/silhouette, PCA, segment profiles
├── models/
│   └── segmentation.joblib        # kmeans + scaler + label map
├── app/
│   └── streamlit_app.py           # RFM in, segment out
├── reports/
│   ├── figures/
│   ├── metrics.json
│   ├── cluster_profile.csv
│   └── rfm_segments.csv
├── requirements.txt
└── README.md
```

## How to run

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.download_data        # optional: full 541,909-row file
python -m src.eda
python -m src.segmentation
python -m src.evaluate
streamlit run app/streamlit_app.py
```

Without the download, every command runs on the 30,000-row sample and the segment sizes change; the code path is identical.

## Limitations

- K-Means assumes roughly spherical clusters in the scaled space; the silhouette of 0.42 is decent but not clean, and DBSCAN or a Gaussian mixture would be the honest next comparison.
- RFM ignores what customers actually buy. Two customers with identical RFM can want completely different products.
- One year of data from one retailer: seasonality is real here (November dominates), and "recency" is measured against a fixed snapshot, not against today.
- Segment names are a convenience. The thresholds behind them are judgement calls, documented in code so they can be argued with.

## Next steps

- Compare against DBSCAN and GMM with the same feature set.
- Add product-category affinity so each segment gets a product recommendation, not only a marketing posture.
- Move from a fixed snapshot to a rolling one so the segments can be recomputed monthly.

---

اقرأ النسخة العربية: [README.ar.md](README.ar.md)
