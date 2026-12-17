"""واجهة Streamlit: تحدد شريحة العميل من مؤشرات RFM.

التشغيل من جذر المشروع:
    streamlit run app/streamlit_app.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
BUNDLE_PATH = ROOT / "models" / "segmentation.joblib"

ADVICE = {
    "Champions": "Protect them: early access, loyalty perks, no discounts they do not need. They are most of the revenue.",
    "Loyal": "Grow them: cross-sell and bundles, keep the purchase rhythm.",
    "New / low value": "Onboard them: second-purchase nudge within the first month, low-cost welcome offer.",
    "At risk": "Win them back: reactivation campaign, ask why they stopped, do not spend a big budget on a small segment.",
    "Needs attention": "Watch: test one targeted offer and measure response before scaling.",
}

st.set_page_config(page_title="Customer Segmentation", page_icon="🧩", layout="centered")


@st.cache_resource
def load_bundle():
    return joblib.load(BUNDLE_PATH)


st.title("Customer Segmentation")
st.caption("RFM + K-Means on the Online Retail dataset. Portfolio project.")

bundle = load_bundle()
st.write("Enter a customer's RFM values to see the segment the model assigns.")
with st.form("rfm"):
    recency = st.slider("Recency (days since last purchase)", 0, 400, 30)
    frequency = st.slider("Frequency (number of invoices)", 1, 100, 5)
    monetary = st.number_input("Monetary (total spend, GBP)", 0.0, 300000.0, 1500.0, step=100.0)
    submitted = st.form_submit_button("Classify")

if submitted:
    row = pd.DataFrame(
        [
            {
                "Recency": recency,
                "Frequency": np.log1p(frequency),
                "Monetary": np.log1p(monetary),
            }
        ]
    )[bundle["features"]]
    scaled = bundle["scaler"].transform(row)
    cluster = int(bundle["kmeans"].predict(scaled)[0])
    segment = bundle["labels"][cluster]
    st.metric("Segment", segment)
    st.info(ADVICE.get(segment, "No rule recorded for this segment."))
    st.caption(f"Cluster {cluster}. The model was fitted on log-transformed Frequency and Monetary.")
