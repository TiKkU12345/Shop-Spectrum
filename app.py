"""Shopper Spectrum: product recommendations and customer segmentation.

Run:  streamlit run app.py
Needs the files written by notebooks/shopper_spectrum.ipynb in ./models/:
    recommender.joblib, rfm_scaler.joblib, rfm_kmeans.joblib, segment_info.json
"""
import difflib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODELS = Path(__file__).parent / "models"

SEGMENT_TEXT = {
    "High-Value": ("success", "Frequent, recent, big spenders.",
                   "Protect and reward them: loyalty perks, early access to new stock, personal service."),
    "Regular": ("info", "Steady buyers, but not premium.",
                "Grow them: bundles, cross-selling and small upgrades to move them towards High-Value."),
    "Occasional": ("warning", "Bought recently, but rarely and for small amounts.",
                   "Encourage a second and third purchase: welcome offers, follow-up emails, product tips."),
    "At-Risk": ("error", "Have not bought for a long time and rarely buy.",
                "Win them back: reactivation discount, a 'we miss you' campaign, ask for feedback."),
}

st.set_page_config(page_title="Shopper Spectrum", page_icon="🛒", layout="wide")


@st.cache_resource
def load_segmentation():
    needed = [MODELS / n for n in ("rfm_scaler.joblib", "rfm_kmeans.joblib", "segment_info.json")]
    if not all(p.exists() for p in needed):
        return None
    return joblib.load(needed[0]), joblib.load(needed[1]), json.loads(needed[2].read_text())


@st.cache_resource
def load_recommender():
    path = MODELS / "recommender.joblib"
    return joblib.load(path) if path.exists() else None


def predict_segment(scaler, kmeans, info, recency, frequency, monetary):
    x = scaler.transform(np.log1p(np.array([[recency, frequency, monetary]], dtype=float)))
    return info["cluster_to_label"][str(int(kmeans.predict(x)[0]))]


def find_matches(query, rec, limit=6):
    """Exact name is handled by the caller. Otherwise: names containing every word, then close spellings."""
    q = query.strip().upper()
    words = q.split()
    contains = [p for p in rec["products"] if all(w in p for w in words)]
    contains.sort(key=lambda p: -rec["customers_per_product"][p])
    if contains:
        return contains[:limit]
    return difflib.get_close_matches(q, rec["products"], n=limit, cutoff=0.5)


def submit():
    st.session_state.submitted = st.session_state.query


def pick(name):
    st.session_state.query = name
    st.session_state.submitted = name


st.title("🛒 Shopper Spectrum")
st.caption("Customer segmentation and product recommendations for an online retailer")

tab_rec, tab_seg = st.tabs(["Product Recommendations", "Customer Segmentation"])

with tab_rec:
    rec = load_recommender()
    if rec is None:
        st.error("models/recommender.joblib not found. Run the notebook first.")
    else:
        st.session_state.setdefault("query", "")
        st.session_state.setdefault("submitted", "")

        st.subheader("Find similar products")
        st.text_input("Product name", key="query", on_change=submit,
                      placeholder="e.g. WHITE HANGING HEART T-LIGHT HOLDER")
        st.button("Get Recommendations", type="primary", on_click=submit)

        examples = sorted(rec["products"], key=lambda p: -rec["customers_per_product"][p])[:3]
        cols = st.columns(len(examples) + 1)
        cols[0].caption("Try an example:")
        for col, name in zip(cols[1:], examples):
            col.button(name.title(), key=f"example_{name}", on_click=pick, args=(name,))

        query = st.session_state.submitted.strip().upper()
        if query:
            if query in rec["customers_per_product"]:
                st.markdown(f"#### Customers who bought **{query.title()}** also bought")
                for rank, (name, score) in enumerate(rec["neighbours"][query][:5], start=1):
                    with st.container(border=True):
                        left, right = st.columns([5, 1])
                        left.markdown(f"**{rank}. {name.title()}**")
                        left.caption(f"Bought by {rec['customers_per_product'][name]:,} customers")
                        right.metric("Similarity", f"{score:.2f}")
            else:
                matches = find_matches(query, rec)
                if matches:
                    st.warning("No product with exactly that name. Did you mean one of these?")
                    for name in matches:
                        st.button(name.title(), key=f"match_{name}", on_click=pick, args=(name,))
                else:
                    st.error("No similar product name found. Try a shorter keyword such as 'heart' or 'bag'.")

        with st.expander("How the recommendations are made"):
            st.write(
                f"Item-based collaborative filtering. Two products are similar when many of the same customers bought both "
                f"(cosine similarity on the customer by product purchase matrix, {len(rec['products']):,} products and "
                f"{rec['n_customers']:,} customers). Products bought by fewer than {rec['min_customers']} customers are not included."
            )

with tab_seg:
    seg = load_segmentation()
    if seg is None:
        st.error("Segmentation model files not found in models/. Run the notebook first.")
    else:
        scaler, kmeans, info = seg
        ranges = info["training_ranges"]
        st.subheader("Predict a customer segment")
        c1, c2, c3 = st.columns(3)
        recency = c1.number_input("Recency (days since last purchase)", min_value=0, max_value=3650, value=30, step=1)
        frequency = c2.number_input("Frequency (number of purchases)", min_value=1, max_value=10000, value=3, step=1)
        monetary = c3.number_input("Monetary (total spend)", min_value=0.01, value=500.0, step=50.0, format="%.2f")

        if st.button("Predict Cluster", type="primary"):
            label = predict_segment(scaler, kmeans, info, recency, frequency, monetary)
            kind, meaning, action = SEGMENT_TEXT[label]
            getattr(st, kind)(f"Segment: {label}")
            st.write(f"**What it means:** {meaning}")
            st.write(f"**Suggested action:** {action}")

            outside = [n for n, v in (("Recency", recency), ("Frequency", frequency), ("Monetary", monetary))
                       if v > ranges[n][1]]
            if outside:
                st.caption("Note: " + ", ".join(outside) + " is above anything in the training data, so treat the result with care.")

            st.markdown("**Typical customer in each segment**")
            table = pd.DataFrame(info["profile"]).T.loc[list(SEGMENT_TEXT)]
            table = table.rename(columns={"customers": "Customers", "% customers": "% of customers", "recency_mean": "Avg recency (days)",
                                          "frequency_mean": "Avg purchases", "monetary_mean": "Avg spend", "% revenue": "% of revenue"})
            st.dataframe(table.round(1), width="stretch")

        with st.expander("How the segments were built"):
            st.write(
                "RFM features (log-transformed and standardised) clustered with KMeans into four groups. "
                f"Recency is counted back from {info['snapshot_date']}, the last date in the data."
            )
