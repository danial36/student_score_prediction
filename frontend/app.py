"""
Streamlit frontend for the Student Exam Score Prediction app.

Run from inside the frontend/ folder (backend must already be running):
    streamlit run app.py
"""

import os
import requests
import streamlit as st
import pandas as pd

BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8000")

st.set_page_config(page_title="Student Exam Score Predictor", page_icon="🎓", layout="centered")
st.title("🎓 Student Exam Score Predictor")
st.caption("Enter a student's profile and get a predicted exam score from the trained model.")


@st.cache_data(ttl=60)
def get_schema():
    r = requests.get(f"{BACKEND_URL}/schema", timeout=10)
    r.raise_for_status()
    return r.json()


@st.cache_data(ttl=60)
def get_metrics():
    r = requests.get(f"{BACKEND_URL}/metrics", timeout=10)
    r.raise_for_status()
    return r.json()


# ---------------------------------------------------------------------------
# Connect to backend
# ---------------------------------------------------------------------------
try:
    schema = get_schema()
except requests.exceptions.RequestException:
    st.error(
        f"Could not reach the backend at {BACKEND_URL}.\n\n"
        "Make sure the FastAPI server is running:\n"
        "`cd backend && uvicorn main:app --reload`"
    )
    st.stop()

categories = schema["categories"]
numeric_ranges = schema["numeric_ranges"]

model_choice = st.sidebar.selectbox(
    "Model",
    options=["rf", "linreg"],
    format_func=lambda x: "Random Forest" if x == "rf" else "Linear Regression",
)

with st.sidebar.expander("Model performance"):
    metrics = get_metrics()
    name = "Random Forest" if model_choice == "rf" else "Linear Regression"
    m = metrics[name]
    st.metric("RMSE", f"{m['rmse']:.2f}")
    st.metric("MAE", f"{m['mae']:.2f}")
    st.metric("R²", f"{m['r2']:.4f}")

# ---------------------------------------------------------------------------
# Application form
# ---------------------------------------------------------------------------
with st.form("student_form"):
    col1, col2 = st.columns(2)

    with col1:
        study_hours = st.number_input(
            "Study Hours (per day)", min_value=0.0,
            value=float(numeric_ranges["study_hours"][0]), step=0.1,
        )
        attendance = st.slider(
            "Attendance (%)",
            min_value=float(numeric_ranges["attendance"][0]),
            max_value=float(numeric_ranges["attendance"][1]),
            value=float(numeric_ranges["attendance"][0]),
        )
        previous_score = st.slider(
            "Previous Score",
            min_value=float(numeric_ranges["previous_score"][0]),
            max_value=float(numeric_ranges["previous_score"][1]),
            value=float(numeric_ranges["previous_score"][0]),
        )

    with col2:
        sleep_hours = st.number_input(
            "Sleep Hours (per day)", min_value=0.0,
            value=float(numeric_ranges["sleep_hours"][0]), step=0.1,
        )
        tutoring = st.selectbox("Tutoring", categories["tutoring"])
        part_time_job_hours = st.number_input(
            "Part-time Job Hours (per day)", min_value=0.0,
            value=float(numeric_ranges["part_time_job_hours"][0]), step=0.1,
        )

    submitted = st.form_submit_button("Predict Exam Score")

if submitted:
    payload = {
        "study_hours": study_hours,
        "attendance": attendance,
        "previous_score": previous_score,
        "sleep_hours": sleep_hours,
        "tutoring": tutoring,
        "part_time_job_hours": part_time_job_hours,
    }

    try:
        r = requests.post(f"{BACKEND_URL}/predict", params={"model": model_choice}, json=payload, timeout=10)
        r.raise_for_status()
        result = r.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Prediction request failed: {e}")
        st.stop()

    st.divider()
    score = result["predicted_exam_score"]
    st.metric("Predicted Exam Score", f"{score:.1f} / 100", help=f"Model used: {result['model_used']}")
    st.progress(min(1.0, score / 100))

# ---------------------------------------------------------------------------
# Feature importance chart
# ---------------------------------------------------------------------------
st.divider()
with st.expander("📊 What drives the Random Forest model's predictions?"):
    try:
        r = requests.get(f"{BACKEND_URL}/feature-importance", timeout=10)
        r.raise_for_status()
        importance_df = pd.DataFrame(r.json()).set_index("feature")
        st.bar_chart(importance_df)
    except requests.exceptions.RequestException:
        st.warning("Could not load feature importance.")
