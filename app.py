"""Interactive Streamlit Admission Chance Predictor & OLS Diagnostics (Jamboree)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "data" / "jamboree_admission.csv"
IMAGES_DIR = ROOT / "images"

st.set_page_config(
    page_title="Jamboree Graduate Admission OLS Predictor",
    page_icon="🎓",
    layout="wide",
)


@st.cache_resource
def train_ols_model():
    df = pd.read_csv(CSV_PATH)
    df.columns = [c.strip() for c in df.columns]
    features = ["GRE Score", "TOEFL Score", "University Rating", "SOP", "LOR", "CGPA", "Research"]
    X = df[features]
    y = df["Chance of Admit"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LinearRegression().fit(X_tr, y_tr)
    pred = model.predict(X_te)
    return df, features, model, float(r2_score(y_te, pred)), float(mean_absolute_error(y_te, pred))


df, features, model, r2, mae = train_ols_model()
st.title("Jamboree Ivy-League Graduate Admission OLS Workbench")
st.caption("Linear Regression · Multicollinearity (VIF) Check · Live Applicant Probability Simulator")

k1, k2, k3 = st.columns(3)
k1.metric("Applicant Profiles", f"{len(df):,}")
k2.metric("Test R-Squared", f"{r2:.4f}")
k3.metric("Test MAE", f"{mae:.4f}")

t1, t2, t3 = st.tabs(["1. Live Admission Simulator", "2. Coefficients & Data", "3. Diagnostic Charts"])
with t1:
    c1, c2, c3 = st.columns(3)
    gre = c1.slider("GRE Score", 290, 340, 324)
    toefl = c2.slider("TOEFL Score", 92, 120, 112)
    cgpa = c3.slider("Undergrad CGPA (10-pt)", 6.8, 9.95, 8.95, 0.05)

    c4, c5, c6, c7 = st.columns(4)
    uni = c4.slider("University Rating", 1, 5, 4)
    sop = c5.slider("SOP Rating", 1.0, 5.0, 4.0, 0.5)
    lor = c6.slider("LOR Rating", 1.0, 5.0, 4.0, 0.5)
    res = c7.selectbox("Research Experience", [1, 0], format_func=lambda v: "Yes (1)" if v == 1 else "No (0)")

    row = np.array([[gre, toefl, uni, sop, lor, cgpa, res]])
    prob = float(np.clip(model.predict(row)[0], 0.0, 1.0))
    st.metric("Predicted Chance of Admit", f"{prob * 100:.1f}%")

with t2:
    coef_df = pd.DataFrame({"Feature": features, "OLS_Coefficient": model.coef_}).sort_values(
        "OLS_Coefficient", ascending=False
    )
    st.bar_chart(coef_df.set_index("Feature")["OLS_Coefficient"])
    st.dataframe(coef_df.round(5), use_container_width=True, hide_index=True)

with t3:
    imgs = sorted(IMAGES_DIR.glob("*.png")) if IMAGES_DIR.exists() else []
    for i in range(0, len(imgs), 2):
        cols = st.columns(2)
        for j, p in enumerate(imgs[i : i + 2]):
            cols[j].image(str(p), caption=p.name, use_container_width=True)
