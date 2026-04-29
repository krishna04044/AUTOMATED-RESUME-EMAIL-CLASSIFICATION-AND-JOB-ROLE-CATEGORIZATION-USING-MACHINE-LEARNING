"""Streamlit web interface for resume classification.

Usage
-----
    streamlit run app.py
"""

from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Ensure the project root is on the Python path so that local modules are found.
sys.path.insert(0, str(Path(__file__).parent))

from inference import JOB_ROLES, ResumeClassifier
from preprocessing import clean_text, extract_text

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Resume Classifier",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Session-level model loading (cached so weights are loaded only once)
# ---------------------------------------------------------------------------


@st.cache_resource
def _load_classifier() -> ResumeClassifier:
    return ResumeClassifier()


classifier = _load_classifier()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("ℹ️ About")
    st.markdown(
        """
        **Resume Classifier** uses two ML models:

        * **BiLSTM Validator** – determines whether the uploaded file is a resume.
        * **Hierarchical Attention Network (HAN)** – classifies valid resumes into one of 8 job-role categories.

        Supported file formats: **PDF, PNG, JPG, JPEG, TIFF, BMP, DOCX**

        ---
        **Mode:** {}
        """.format(
            "🧠 Neural (pre-trained weights loaded)"
            if classifier.using_neural
            else "🔍 Heuristic (keyword-based demo)"
        )
    )

# ---------------------------------------------------------------------------
# Main content
# ---------------------------------------------------------------------------

st.title("📄 Automated Resume Classifier")
st.markdown(
    "Upload one or more resume files. The system will validate each file as a resume "
    "and — if valid — classify it into a job-role category with confidence scores."
)

uploaded_files = st.file_uploader(
    "Upload file(s)",
    type=["pdf", "png", "jpg", "jpeg", "tiff", "bmp", "docx"],
    accept_multiple_files=True,
    help="You may upload multiple files at once.",
)

if not uploaded_files:
    st.info("👆 Upload one or more resume files to get started.")
    st.stop()

# ---------------------------------------------------------------------------
# Process each file
# ---------------------------------------------------------------------------

results_records: list[dict] = []

for uploaded_file in uploaded_files:
    st.divider()
    st.subheader(f"📁 {uploaded_file.name}")

    file_bytes = uploaded_file.read()

    # ---- Text extraction ------------------------------------------------
    with st.spinner("Extracting text…"):
        try:
            raw_text = extract_text(file_bytes, uploaded_file.name)
            text = clean_text(raw_text)
        except Exception as exc:
            st.error(f"❌ Could not extract text: {exc}")
            continue

    if not text.strip():
        st.warning("⚠️ No text could be extracted from this file.")
        continue

    with st.expander("📝 Extracted text (preview)", expanded=False):
        st.text(text[:2000] + ("…" if len(text) > 2000 else ""))

    # ---- Inference -------------------------------------------------------
    with st.spinner("Running classification…"):
        result = classifier.run(text)

    # ---- Validation result -----------------------------------------------
    col_a, col_b = st.columns(2)

    with col_a:
        is_resume = result["is_resume"]
        val_conf = result["validation_confidence"]
        badge = "✅ Resume" if is_resume else "❌ Not a Resume"
        colour = "green" if is_resume else "red"
        st.markdown(f"**Document type:** :{colour}[{badge}]")
        st.metric("Validation confidence", f"{val_conf * 100:.1f}%")

    # ---- Classification result (only when valid resume) ------------------
    with col_b:
        if is_resume and result["job_role"]:
            role = result["job_role"]
            cls_conf = result["classification_confidence"]
            st.markdown(f"**Predicted role:** `{role}`")
            st.metric("Classification confidence", f"{cls_conf * 100:.1f}%")
        elif not is_resume:
            st.info("Job-role classification skipped (not a resume).")

    # ---- Confidence bar chart for all roles ------------------------------
    if is_resume and result["all_role_scores"]:
        st.markdown("**Role confidence scores**")
        scores = result["all_role_scores"]
        chart_df = pd.DataFrame(
            {"Job Role": list(scores.keys()), "Confidence": list(scores.values())}
        ).sort_values("Confidence", ascending=False)
        st.bar_chart(chart_df.set_index("Job Role"))

    # ---- Accumulate for download -----------------------------------------
    record = {
        "filename": uploaded_file.name,
        "is_resume": result["is_resume"],
        "validation_confidence": result["validation_confidence"],
        "job_role": result.get("job_role", ""),
        "classification_confidence": result.get("classification_confidence", ""),
    }
    if result["all_role_scores"]:
        for role_name, score in result["all_role_scores"].items():
            record[f"score_{role_name}"] = score
    results_records.append(record)

# ---------------------------------------------------------------------------
# Download section
# ---------------------------------------------------------------------------

if results_records:
    st.divider()
    st.subheader("⬇️ Download Results")

    results_df = pd.DataFrame(results_records)

    col1, col2 = st.columns(2)

    with col1:
        csv_buffer = io.StringIO()
        results_df.to_csv(csv_buffer, index=False)
        st.download_button(
            label="Download as CSV",
            data=csv_buffer.getvalue().encode("utf-8"),
            file_name="resume_classification_results.csv",
            mime="text/csv",
        )

    with col2:
        json_str = results_df.to_json(orient="records", indent=2)
        st.download_button(
            label="Download as JSON",
            data=json_str.encode("utf-8"),
            file_name="resume_classification_results.json",
            mime="application/json",
        )

    with st.expander("📊 Results table", expanded=True):
        display_cols = [
            "filename",
            "is_resume",
            "validation_confidence",
            "job_role",
            "classification_confidence",
        ]
        st.dataframe(
            results_df[display_cols],
            use_container_width=True,
            hide_index=True,
        )
