
app.py
100%
import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from scipy.sparse import csr_matrix, hstack

from features import SocialMediaClueExtractor, clean_text, extract_clue_dict

st.set_page_config(page_title="Fake Job Ad Detector", page_icon="🛡️", layout="centered")
st.title("🛡️ Fake Job Advertisement Detector")
st.caption("Paste a Telegram or Facebook job post to check risk signals and ML prediction.")

artifacts_dir = Path("artifacts")
tfidf = joblib.load(artifacts_dir / "tfidf.joblib")
clue_extractor: SocialMediaClueExtractor = joblib.load(artifacts_dir / "clue_extractor.joblib")
scaler = joblib.load(artifacts_dir / "scaler.joblib")
model = joblib.load(artifacts_dir / "best_model.joblib")

metrics_path = artifacts_dir / "metrics.json"
if metrics_path.exists():
    meta = json.loads(metrics_path.read_text())
    best = meta["best_model"]
    st.info(f"Active model: **{best}** | Test F1: **{meta['results'][best]['f1']:.3f}**")

post_text = st.text_area("Job Advertisement Text", height=200, placeholder="Paste the job ad here...")
col1, col2 = st.columns(2)
has_company = col1.checkbox("Company profile / official info included", value=True)
has_logo = col2.checkbox("Official company logo present", value=True)

if st.button("Analyze Job Post", type="primary"):
    cleaned = clean_text(post_text)
    if len(cleaned) < 10:
        st.error("Please enter a longer job advertisement.")
        st.stop()

    row_df = pd.DataFrame([{
        "full_text": cleaned,
        "company_profile": "provided" if has_company else "",
        "has_company_logo": 1 if has_logo else 0,
    }])

    X_full = hstack([
        tfidf.transform(row_df["full_text"]),
        csr_matrix(scaler.transform(clue_extractor.transform(row_df))),
    ]).tocsr()

    prob_fake = float(model.predict_proba(X_full)[0, 1])
    if prob_fake >= 0.5:
        st.error(f"**Likely FAKE** — Scam probability: **{prob_fake:.1%}**")
    else:
        st.success(f"**Likely REAL** — Scam probability: **{prob_fake:.1%}**")

    clues = extract_clue_dict(cleaned, has_company_info=has_company, has_logo=has_logo)
    triggered = {k: v for k, v in clues.items() if v > 0}
    st.subheader("Detected Warning Signs")
    if triggered:
        st.table(pd.DataFrame([{"Clue": k, "Score / Count": v} for k, v in triggered.items()]))
    else:
        st.write("No obvious heuristic red flags detected.")
Displaying app.py.
