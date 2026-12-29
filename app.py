import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from scipy.sparse import csr_matrix, hstack
from features import SocialMediaClueExtractor, clean_text

st.set_page_config(page_title="Fake Job Ad Detector", page_icon="🛡️", layout="centered")
st.title("🛡️ Fake Job Advertisement Detector")
st.caption("Paste a Telegram or Facebook job post to check risk signals and ML prediction.")

def load_artifact(name: str):
    for p in (Path("artifacts") / name, Path(name)):
        if p.exists():
            return joblib.load(p)
    raise FileNotFoundError(f"Missing {name} in artifacts/ or root")

tfidf = load_artifact("tfidf.joblib")
clue_extractor: SocialMediaClueExtractor = load_artifact("clue_extractor.joblib")
scaler = load_artifact("scaler.joblib")
model = load_artifact("best_model.joblib")

metrics_path = Path("artifacts") / "metrics.json"
if metrics_path.exists():
    meta = json.loads(metrics_path.read_text(encoding="utf-8"))
    best = meta.get("best_model")
    results = meta.get("results", {})
    if best and best in results and "f1" in results[best]:
        st.info(f"Active model: **{best}** | Test F1: **{results[best]['f1']:.3f}**")
    elif best:
        st.info(f"Active model: **{best}**")

post_text = st.text_area("Job Advertisement Text", height=200, placeholder="Paste the job ad here...")
col1, col2 = st.columns(2)
has_company = col1.checkbox("Company profile / official info included", value=True)
has_logo = col2.checkbox("Official company logo present", value=True)

if st.button("Analyze Job Post", type="primary"):
    cleaned = clean_text(post_text)
    if len(cleaned) < 10:
        st.warning("Please paste a longer job advertisement.")
    else:
        X_text = tfidf.transform([cleaned])
        clue_dict = extract_clue_dict(post_text, has_company=has_company, has_logo=has_logo)
        X_clues = clue_extractor.transform([clue_dict])
        X_clues_scaled = scaler.transform(X_clues)
        X_final = hstack([X_text, csr_matrix(X_clues_scaled)])

        pred = model.predict(X_final)[0]
        proba = model.predict_proba(X_final)[0][1] if hasattr(model, "predict_proba") else None

        if pred == 1:
            st.error(f"High risk: Likely FAKE job advertisement" + (f" ({proba:.1%})" if proba is not None else ""))
        else:
            st.success(f"Lower risk: Likely REAL job advertisement" + (f" ({1 - proba:.1%})" if proba is not None else ""))

        st.subheader("Detected Risk Signals")
        st.json(clue_dict)