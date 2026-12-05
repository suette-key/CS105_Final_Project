"""
Heart Disease Risk Predictor — Streamlit Web Application (Member 3)
Run locally from repository root:
    streamlit run app/app.py
"""

from __future__ import annotations

from pathlib import Path
import sys
from pathlib import Path
import sys
import traceback

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from utils import (
    RESULTS_DIR,
    explain_single_prediction,
    get_category_options,
    load_final_model,
    load_metrics,
    load_schema,
    validate_inputs,
)

st.set_page_config(
    page_title="Heart Disease Risk Predictor",
    page_icon="❤️",
    layout="wide",
)


@st.cache_resource
def get_model():
    return load_final_model()


def init_form_state() -> None:
    defaults = {
        "input_age": "54",
        "input_trestbps": "130",
        "input_chol": "240",
        "input_thalach": "150",
        "input_oldpeak": "1.0",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def set_preset(age: str, trestbps: str, chol: str, thalach: str, oldpeak: str) -> None:
    st.session_state["input_age"] = age
    st.session_state["input_trestbps"] = trestbps
    st.session_state["input_chol"] = chol
    st.session_state["input_thalach"] = thalach
    st.session_state["input_oldpeak"] = oldpeak


def render_disclaimer() -> None:
    st.warning(
        "**Educational Disclaimer:** This application is built for academic and educational "
        "awareness using the UCI Cleveland Heart Disease dataset (1988, 303 records). "
        "It is **not** a medical device and must **not** be used for clinical diagnosis or treatment decisions."
    )


def render_predictor_page(model, schema: dict, metrics: dict) -> None:
    init_form_state()

    st.title("Heart Disease Risk Predictor")
    st.caption(
        "Enter patient clinical indicators below to estimate heart disease risk and inspect key contributing factors."
    )
    render_disclaimer()

    # Align dropdown codes dynamically to Member 1's train.csv encoding
    sex_opts = get_category_options(schema, "sex", {0: "Female", 1: "Male"})
    cp_opts = get_category_options(
        schema,
        "cp",
        {
            0: "Typical Angina",
            1: "Atypical Angina",
            2: "Non-anginal Pain",
            3: "Asymptomatic",
            4: "Asymptomatic",
        },
    )
    fbs_opts = get_category_options(
        schema, "fbs", {0: "No (<= 120 mg/dL)", 1: "Yes (> 120 mg/dL)"}
    )
    restecg_opts = get_category_options(
        schema,
        "restecg",
        {
            0: "Normal",
            1: "ST-T Wave Abnormality",
            2: "Left Ventricular Hypertrophy",
        },
    )
    exang_opts = get_category_options(schema, "exang", {0: "No", 1: "Yes"})
    slope_opts = get_category_options(
        schema,
        "slope",
        {0: "Upsloping", 1: "Flat", 2: "Downsloping", 3: "Downsloping"},
    )
    ca_opts = get_category_options(
        schema, "ca", {0: "0 Vessels", 1: "1 Vessel", 2: "2 Vessels", 3: "3 Vessels"}
    )
    thal_opts = get_category_options(
        schema,
        "thal",
        {3: "Normal", 6: "Fixed Defect", 7: "Reversible Defect"},
    )

    st.subheader("Quick Demo Presets (Optional)")
    p1, p2, p3 = st.columns(3)
    with p1:
        if st.button("Load Low-Risk Sample", use_container_width=True):
            set_preset("41", "118", "204", "172", "0.2")
            st.rerun()
    with p2:
        if st.button("Load High-Risk Sample", use_container_width=True):
            set_preset("65", "155", "286", "108", "2.8")
            st.rerun()
    with p3:
        if st.button("Clear Numeric Fields (Test Validation)", use_container_width=True):
            set_preset("", "", "", "", "")
            st.rerun()

    with st.form("prediction_form"):
        st.subheader("Patient Clinical Measurements")
        c1, c2, c3 = st.columns(3)

        with c1:
            age = st.text_input("Age (1–120 years)", key="input_age", placeholder="e.g., 54")
            sex = st.selectbox(
                "Biological Sex",
                options=list(sex_opts.keys()),
                format_func=lambda k: sex_opts[k],
            )
            cp = st.selectbox(
                "Chest Pain Type (cp)",
                options=list(cp_opts.keys()),
                format_func=lambda k: cp_opts[k],
            )
            trestbps = st.text_input(
                "Resting Blood Pressure (50–250 mm Hg)",
                key="input_trestbps",
                placeholder="e.g., 130",
            )
            chol = st.text_input(
                "Serum Cholesterol (100–600 mg/dL)",
                key="input_chol",
                placeholder="e.g., 240",
            )

        with c2:
            fbs = st.selectbox(
                "Fasting Blood Sugar > 120 mg/dL (fbs)",
                options=list(fbs_opts.keys()),
                format_func=lambda k: fbs_opts[k],
            )
            restecg = st.selectbox(
                "Resting ECG Result (restecg)",
                options=list(restecg_opts.keys()),
                format_func=lambda k: restecg_opts[k],
            )
            thalach = st.text_input(
                "Max Heart Rate Achieved (60–220 bpm)",
                key="input_thalach",
                placeholder="e.g., 150",
            )
            exang = st.selectbox(
                "Exercise-Induced Angina (exang)",
                options=list(exang_opts.keys()),
                format_func=lambda k: exang_opts[k],
            )

        with c3:
            oldpeak = st.text_input(
                "ST Depression — Oldpeak (0.0–10.0)",
                key="input_oldpeak",
                placeholder="e.g., 1.0",
            )
            slope = st.selectbox(
                "Peak Exercise ST Slope (slope)",
                options=list(slope_opts.keys()),
                format_func=lambda k: slope_opts[k],
            )
            ca = st.selectbox(
                "Major Vessels Colored (ca)",
                options=list(ca_opts.keys()),
                format_func=lambda k: ca_opts[k],
            )
            thal = st.selectbox(
                "Thalassemia Result (thal)",
                options=list(thal_opts.keys()),
                format_func=lambda k: thal_opts[k],
            )

        submitted = st.form_submit_button(
            "Predict Heart Disease Risk", type="primary", use_container_width=True
        )

    if not submitted:
        return

    raw_inputs = {
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal,
    }

    is_valid, errors, cleaned = validate_inputs(raw_inputs)
    if not is_valid:
        st.error("Please fix the following input validation issues before submitting:")
        for err in errors:
            st.markdown(f"- {err}")
        return

    try:
        feature_order = list(schema.get("features", {}).keys()) or list(cleaned.keys())
        ordered_row = {col: cleaned[col] for col in feature_order if col in cleaned}
        input_df = pd.DataFrame([ordered_row])

        pred_class = int(model.predict(input_df)[0])
        if hasattr(model, "predict_proba"):
            prob_high = float(model.predict_proba(input_df)[0][1])
        else:
            prob_high = float(pred_class)

        risk_label = "High Risk" if pred_class == 1 else "Low Risk"
        confidence = prob_high if pred_class == 1 else (1.0 - prob_high)

        st.divider()
        st.subheader("Prediction Result")

        res_col1, res_col2 = st.columns([1, 2])
        with res_col1:
            if pred_class == 1:
                st.error(f"### {risk_label}")
            else:
                st.success(f"### {risk_label}")
            st.metric("Estimated Heart Disease Probability", f"{prob_high * 100:.1f}%")
            st.metric("Prediction Confidence", f"{confidence * 100:.1f}%")
            st.progress(min(max(prob_high, 0.0), 1.0))

        with res_col2:
            st.markdown("#### Plain-Language Interpretation")
            if pred_class == 1:
                st.write(
                    f"Based on the entered clinical indicators, the model estimates a **High Risk** "
                    f"({prob_high * 100:.1f}% probability) of heart disease presence. "
                    "For actual health concerns, please consult a licensed physician."
                )
            else:
                st.write(
                    f"Based on the entered clinical indicators, the model estimates a **Low Risk** "
                    f"({prob_high * 100:.1f}% probability) of heart disease presence. "
                    "Continue routine health check-ups as recommended by a healthcare professional."
                )

            st.markdown("#### Top 3 Contributing Features")
            top3 = explain_single_prediction(model, input_df, metrics)
            if top3:
                exp_df = pd.DataFrame(top3)
                for item in top3:
                    arrow = "⬆️" if item["direction"] == "Increases Risk" else "⬇️"
                    st.markdown(
                        f"- **{item['label']}** (input: `{item['value']}`) — "
                        f"{arrow} *{item['direction']}* (impact score: `{item['impact']:+.4f}`)"
                    )

                fig, ax = plt.subplots(figsize=(6, 2.5))
                colors = ["#f85149" if v >= 0 else "#388bfd" for v in exp_df["impact"]]
                ax.barh(exp_df["label"], exp_df["impact"], color=colors)
                ax.axvline(0, color="#8b949e", linewidth=0.8)
                ax.set_xlabel("Feature Contribution Score")
                ax.set_title("Top 3 Local Feature Drivers")
                ax.invert_yaxis()
                fig.patch.set_facecolor("#0d1117")
                ax.set_facecolor("#161b22")
                ax.tick_params(colors="#e6edf3")
                ax.xaxis.label.set_color("#e6edf3")
                ax.title.set_color("#e6edf3")
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

    except Exception:
        st.error(
            "Unable to generate a prediction right now due to an unexpected input or model error. "
            "Please verify your entries and try again."
        )


def render_about_page(metrics: dict) -> None:
    st.title("About the Model")
    render_disclaimer()

    st.subheader("Model & Dataset Overview")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            f"""
            - **Selected Algorithm:** `{metrics.get('model_name', 'N/A')}`
            - **Task Type:** Binary Classification (`0 = Low Risk`, `1 = High Risk`)
            - **Pipeline Artifact:** `models/final_model.joblib` (preprocessing + classifier)
            - **Held-Out Test Samples:** `{metrics.get('test_samples', 'N/A')}`
            """
        )
    with col2:
        st.markdown(
            """
            - **Dataset:** Heart Disease (UCI Cleveland) — 303 patients × 13 clinical features
            - **APA 7th Citation:** Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1988).
              *Heart Disease* [Dataset]. UCI Machine Learning Repository.
              https://doi.org/10.24432/C52P4X
            """
        )

    st.subheader("Held-Out Test Set Performance")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Accuracy", f"{metrics.get('accuracy', 0) * 100:.1f}%")
    m2.metric("Precision (Macro)", f"{metrics.get('precision_macro', 0) * 100:.1f}%")
    m3.metric("Recall (Macro)", f"{metrics.get('recall_macro', 0) * 100:.1f}%")
    m4.metric("F1-Score (Macro)", f"{metrics.get('f1_macro', 0) * 100:.1f}%")
    m5.metric("ROC-AUC", f"{metrics.get('roc_auc', 0):.3f}")

    if "per_class" in metrics:
        st.markdown("#### Per-Class Breakdown")
        st.dataframe(pd.DataFrame(metrics["per_class"]).T, use_container_width=True)

    st.subheader("Evaluation & Interpretability Visuals")
    fig_dir = RESULTS_DIR / "figures"
    v1, v2 = st.columns(2)
    with v1:
        cm_img = fig_dir / "05_confusion_matrix.png"
        if cm_img.exists():
            st.image(str(cm_img), caption="Held-Out Test Confusion Matrix", use_container_width=True)
        cal_img = fig_dir / "06_calibration_curve.png"
        if cal_img.exists():
            st.image(str(cal_img), caption="Probability Calibration Curve", use_container_width=True)
    with v2:
        fi_img = fig_dir / "08_top5_feature_importance.png"
        if fi_img.exists():
            st.image(str(fi_img), caption="Top 5 Global Feature Importances", use_container_width=True)
        shap_img = fig_dir / "09_shap_summary.png"
        if shap_img.exists():
            st.image(str(shap_img), caption="SHAP Feature Impact Summary", use_container_width=True)


def main() -> None:
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["Risk Predictor", "About the Model"])
    st.sidebar.divider()
    st.sidebar.caption("CS 105 Final Project — BSCS-4A")

    schema = load_schema()
    metrics = load_metrics()

    try:
        model = get_model()
    except Exception as e:
        print("MODEL LOAD ERROR:", repr(e))
        traceback.print_exc()
        st.error(
            "The trained prediction model could not be loaded. "
            "Ensure `models/final_model.joblib` exists by running `notebooks/03_Evaluation.ipynb`."
        )
        return

    if page == "Risk Predictor":
        render_predictor_page(model, schema, metrics)
    else:
        render_about_page(metrics)


if __name__ == "__main__":
    main()