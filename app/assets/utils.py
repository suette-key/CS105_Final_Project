"""
Utility functions for input validation, model loading, and local prediction explanations.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

try:
    import shap

    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
DATA_DIR = BASE_DIR / "data" / "processed"

FEATURE_LABELS: dict[str, str] = {
    "age": "Age (years)",
    "sex": "Biological Sex",
    "cp": "Chest Pain Type",
    "trestbps": "Resting Blood Pressure (mm Hg)",
    "chol": "Serum Cholesterol (mg/dL)",
    "fbs": "Fasting Blood Sugar > 120 mg/dL",
    "restecg": "Resting ECG Result",
    "thalach": "Max Heart Rate Achieved (bpm)",
    "exang": "Exercise-Induced Angina",
    "oldpeak": "ST Depression (Oldpeak)",
    "slope": "Peak Exercise ST Slope",
    "ca": "Major Vessels Colored (0–3)",
    "thal": "Thalassemia Result",
}

NUMERIC_BOUNDS: dict[str, tuple[float, float, str]] = {
    "age": (1, 120, "Age must be between 1 and 120 years."),
    "trestbps": (50, 250, "Resting blood pressure must be between 50 and 250 mm Hg."),
    "chol": (100, 600, "Cholesterol must be between 100 and 600 mg/dL."),
    "thalach": (60, 220, "Maximum heart rate must be between 60 and 220 bpm."),
    "oldpeak": (0.0, 10.0, "ST depression (oldpeak) must be between 0.0 and 10.0."),
}


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_final_model():
    model_path = MODELS_DIR / "final_model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(
            "Model artifact 'models/final_model.joblib' is missing. "
            "Run 'notebooks/03_Evaluation.ipynb' first."
        )
    return joblib.load(model_path)


def load_schema() -> dict[str, Any]:
    return load_json(RESULTS_DIR / "feature_schema.json")


def load_metrics() -> dict[str, Any]:
    return load_json(RESULTS_DIR / "test_metrics.json")


def get_category_options(
    schema: dict[str, Any], col: str, default_map: dict[Any, str]
) -> dict[Any, str]:
    """Align dropdown codes with the exact unique values recorded in train.csv."""
    observed = schema.get("features", {}).get(col, {}).get("unique_values", [])
    if not observed:
        return default_map

    if all(v in default_map for v in observed):
        return {v: default_map[v] for v in observed}

    labels = list(default_map.values())
    mapped = {}
    for idx, val in enumerate(observed):
        label = labels[idx] if idx < len(labels) else f"Category {val}"
        mapped[val] = f"{label} ({val})"
    return mapped


def validate_inputs(raw_inputs: dict[str, Any]) -> tuple[bool, list[str], dict[str, float]]:
    """Validate required fields, numeric types, and safe physiological ranges."""
    errors: list[str] = []
    cleaned: dict[str, float] = {}

    for field, value in raw_inputs.items():
        if value is None or str(value).strip() == "":
            label = FEATURE_LABELS.get(field, field)
            errors.append(f"**{label}** is required and cannot be left blank.")
            continue

        try:
            num_val = float(value)
        except (TypeError, ValueError):
            label = FEATURE_LABELS.get(field, field)
            errors.append(f"**{label}** must be a valid number.")
            continue

        if field in NUMERIC_BOUNDS:
            low, high, msg = NUMERIC_BOUNDS[field]
            if not (low <= num_val <= high):
                errors.append(msg)
                continue

        cleaned[field] = num_val

    return len(errors) == 0, errors, cleaned


def _map_transformed_to_raw(name: str, raw_features: list[str]) -> str:
    clean = str(name).split("__")[-1]
    for col in sorted(raw_features, key=len, reverse=True):
        if clean == col or clean.startswith(f"{col}_"):
            return col
    return clean


def explain_single_prediction(
    pipeline: Any, input_df: pd.DataFrame, metrics: dict[str, Any]
) -> list[dict[str, Any]]:
    """Return top 3 contributing features with impact magnitude and direction."""
    raw_features = list(input_df.columns)
    has_steps = hasattr(pipeline, "steps") and len(pipeline.steps) > 1
    estimator = pipeline.steps[-1][1] if hasattr(pipeline, "steps") else pipeline
    prep = pipeline[:-1] if has_steps else None

    if SHAP_AVAILABLE:
        try:
            if prep is not None:
                X_one = prep.transform(input_df)
                X_one = X_one.toarray() if hasattr(X_one, "toarray") else X_one
                try:
                    t_names = list(prep.get_feature_names_out())
                except Exception:
                    t_names = raw_features
            else:
                X_one = input_df.to_numpy()
                t_names = raw_features

            sv = None
            if hasattr(estimator, "feature_importances_"):
                raw_sv = shap.TreeExplainer(estimator).shap_values(X_one)
                if isinstance(raw_sv, list):
                    sv = np.asarray(raw_sv[1])[0]
                elif np.asarray(raw_sv).ndim == 3:
                    sv = np.asarray(raw_sv)[0, :, 1]
                else:
                    sv = np.asarray(raw_sv)[0]
            elif hasattr(estimator, "coef_"):
                train_path = DATA_DIR / "train.csv"
                if train_path.exists():
                    bg_df = pd.read_csv(train_path)[raw_features]
                    X_bg = prep.transform(bg_df) if prep is not None else bg_df.to_numpy()
                    X_bg = X_bg.toarray() if hasattr(X_bg, "toarray") else X_bg
                    sv = np.asarray(
                        shap.LinearExplainer(estimator, X_bg).shap_values(X_one)
                    )[0]
            elif hasattr(estimator, "predict_proba"):
                train_path = DATA_DIR / "train.csv"
                if train_path.exists():
                    bg_df = pd.read_csv(train_path)[raw_features]
                    X_bg = prep.transform(bg_df) if prep is not None else bg_df.to_numpy()
                    X_bg = X_bg.toarray() if hasattr(X_bg, "toarray") else X_bg
                    bg_sub = shap.sample(X_bg, min(25, len(X_bg)), random_state=42)
                    sv = np.asarray(
                        shap.KernelExplainer(
                            lambda x: estimator.predict_proba(x)[:, 1], bg_sub
                        ).shap_values(X_one, nsamples=50)
                    )[0]

            if sv is not None and len(sv) == len(t_names):
                agg: dict[str, float] = {col: 0.0 for col in raw_features}
                for name, val in zip(t_names, sv):
                    col = _map_transformed_to_raw(name, raw_features)
                    if col in agg:
                        agg[col] += float(val)

                ranked = sorted(agg.items(), key=lambda kv: abs(kv[1]), reverse=True)[:3]
                return [
                    {
                        "feature": col,
                        "label": FEATURE_LABELS.get(col, col),
                        "value": input_df[col].iloc[0],
                        "impact": round(val, 4),
                        "direction": "Increases Risk" if val >= 0 else "Decreases Risk",
                    }
                    for col, val in ranked
                ]
        except Exception:
            pass

    # Graceful fallback to global Top 3 features from test_metrics.json
    top_feats = list(metrics.get("top_5_features", {}).items())[:3]
    return [
        {
            "feature": col,
            "label": FEATURE_LABELS.get(col, col),
            "value": input_df[col].iloc[0] if col in input_df.columns else "N/A",
            "impact": round(float(score), 4),
            "direction": "Key Global Predictor",
        }
        for col, score in top_feats
    ]