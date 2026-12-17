"""تحميل بيانات Online Retail، تنظيفها، وحساب RFM لكل عميل."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FULL_CSV = ROOT / "data" / "raw" / "online_retail.csv"
FULL_XLSX = ROOT / "data" / "raw" / "Online Retail.xlsx"
SAMPLE_PATH = ROOT / "data" / "online_retail_sample.csv"


def load_raw(path: str | Path | None = None) -> pd.DataFrame:
    """بيقرأ الملف الكامل لو موجود، وإلا الـ sample المرفوع في الريبو."""
    if path is not None:
        p = Path(path)
    elif FULL_CSV.exists():
        p = FULL_CSV
    elif FULL_XLSX.exists():
        p = FULL_XLSX
    else:
        p = SAMPLE_PATH

    if p.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(p)
    else:
        df = pd.read_csv(p)
    df.attrs["source_path"] = str(p)
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """تنظيف: حذف بدون CustomerID، المرتجعات (Quantity سالب)، والأسعار الصفرية."""
    df = df.copy()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    before = len(df)
    df = df.dropna(subset=["CustomerID"])
    after_missing_id = len(df)

    # المرتجعات بتتسجل بـ Quantity سالبة، ومش بتعبر عن سلوك شرائي عادي
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    after_returns = len(df)

    df["CustomerID"] = df["CustomerID"].astype(int)
    df["Revenue"] = df["Quantity"] * df["UnitPrice"]

    df.attrs.update(
        {
            "rows_raw": before,
            "dropped_missing_customer_id": before - after_missing_id,
            "dropped_returns_or_zero_price": after_missing_id - after_returns,
            "rows_clean": after_returns,
        }
    )
    return df


def build_rfm(df: pd.DataFrame) -> pd.DataFrame:
    """RFM: Recency (أيام من آخر شراء)، Frequency (عدد الفواتير)، Monetary (إجمالي الشراء)."""
    snapshot = df["InvoiceDate"].max() + pd.Timedelta(days=1)
    rfm = (
        df.groupby("CustomerID")
        .agg(
            Recency=("InvoiceDate", lambda s: (snapshot - s.max()).days),
            Frequency=("InvoiceNo", "nunique"),
            Monetary=("Revenue", "sum"),
        )
        .reset_index()
    )
    rfm.attrs["snapshot_date"] = str(snapshot.date())
    return rfm
