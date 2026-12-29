import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from PIL import Image
import pytesseract
from scipy.sparse import csr_matrix, hstack
import streamlit as st

st.set_page_config(page_title="Fake Job Advertisement Detector", layout="centered")

BASE_DIR = Path(__file__).resolve().parent


def clean_text(text: str) -> str:
    if not text:
        return ""
    return " ".join(str(text).split()).strip()


def load_artifact(name: str):
    candidates = [
        BASE_DIR / name,
        BASE_DIR / "artifacts" / name,
        Path("artifacts") / name,
    ]
    for path in candidates:
        if path.exists():
            return joblib.load(path)
    return None


# --- Safe feature extractor (prevents NameError: extract_clue_dict) ---
try:
    from features import extract_clue_dict
except ImportError:
    def extract_clue_dict(text: str, has_company: bool = False, has_logo: bool = False) -> dict:
        return {
            "has_company": int(has_company),
            "has_logo": int(has_logo),
            "char_len": len(text or ""),
            "word_count": len((text or "").split()),
        }


model = load_artifact("best_model.joblib")
scaler = load_artifact("scaler.joblib")
clue_extractor = load_artifact("clue_extractor.joblib")
tfidf = load_artifact("tfidf.joblib")
if tfidf is None:
    tfidf = load_artifact("vectorizer.joblib")

st.title("Fake Job Advertisement Detector")
st.caption("Paste a Telegram or Facebook job post, or upload an image to check risk signals and ML prediction.")

# --- Metrics banner ---
metrics_candidates = [
    BASE_DIR / "artifacts" / "metrics.json",
    Path("artifacts") / "metrics.json",
]
metrics_path = next((p for p in metrics_candidates if p.exists()), None)
if metrics_path is not None:
    try:
        meta = json.loads(metrics_path.read_text(encoding="utf-8"))
        best = meta.get("best_model")
        results = meta.get("results", {})
        if best and best in results and "f1" in results[best]:
            st.info(f"Active model: **{best}** | Test F1: **{results[best]['f1']:.3f}**")
        elif best:
            st.info(f"Active model: **{best}**")
    except Exception:
        pass

# --- OCR Image Uploader ---
if "post_text" not in st.session_state:
    st.session_state["post_text"] = ""

uploaded_image = st.file_uploader(
    "Upload job advertisement image (optional)",
    type=["png", "jpg", "jpeg"],
)

if uploaded_image is not None:
    image = Image.open(uploaded_image)
    st.image(image, caption="Uploaded job advertisement", use_container_width=True)
    with st.spinner("Reading text from image (OCR)..."):
        try:
            ocr_text = pytesseract.image_to_string(image, lang="eng+amh").strip()
        except pytesseract.TesseractError:
            ocr_text = pytesseract.image_to_string(image, lang="eng").strip()

    if ocr_text:
        if st.button("Use extracted text"):
            st.session_state["post_text"] = ocr_text
            st.rerun()
        with st.expander("Preview extracted OCR text"):
            st.write(ocr_text)
    else:
        st.warning("No readable text was detected in the image. Try a clearer screenshot or paste text manually.")

post_text = st.text_area(
    "Job Advertisement Text",
    key="post_text",
    height=200,
    placeholder="Paste the job ad here...",
)

col1, col2 = st.columns(2)
with col1:
    has_company = st.checkbox("Company profile / official info included", value=True)
with col2:
    has_logo = st.checkbox("Official company logo present", value=True)

if st.button("Analyze Job Post", type="primary"):
    cleaned = clean_text(post_text)
    if len(cleaned) < 10:
        st.error("Please enter a longer job advertisement.")
        st.stop()

    if model is None or scaler is None or clue_extractor is None or tfidf is None:
        st.error("Missing required model artifacts (best_model.joblib, scaler.joblib, clue_extractor.joblib, or TF-IDF vectorizer).")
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

    if hasattr(model, "predict_proba"):
        prob_fake = float(model.predict_proba(X_full)[0, 1])
        if prob_fake >= 0.5:
            st.error(f"High Risk / Likely Fake ({prob_fake:.1%} probability)")
        else:
            st.success(f"Low Risk / Likely Legitimate ({1 - prob_fake:.1%} confidence)")
    else:
        pred = int(model.predict(X_full)[0])
        if pred == 1:
            st.error("High Risk / Likely Fake")
        else:
            st.success("Low Risk / Likely Legitimate")

    clue_dict = extract_clue_dict(post_text, has_company=has_company, has_logo=has_logo)
    st.subheader("Detected Risk Signals")
    st.json(clue_dict)