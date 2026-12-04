"""
Reusable data acquisition, cleaning, splitting, and preprocessing pipeline
for the UCI Heart Disease (Cleveland) dataset.
"""

import os
import joblib
import pandas as pd
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

NUMERICAL_COLS = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL_COLS = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]


def load_and_clean_data(raw_dir: str = "data/raw", processed_dir: str = "data/processed") -> pd.DataFrame:
    """Fetch UCI Heart Disease (id=45), binarize target, and save raw/cleaned CSVs."""
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(processed_dir, exist_ok=True)

    dataset = fetch_ucirepo(id=45)
    df_raw = pd.concat([dataset.data.features, dataset.data.targets], axis=1)
    df_raw.to_csv(os.path.join(raw_dir, "heart_disease_raw.csv"), index=False)

    df_clean = df_raw.copy()
    df_clean["target"] = (df_clean["num"] > 0).astype(int)
    df_clean = df_clean.drop(columns=["num"])
    df_clean.to_csv(os.path.join(processed_dir, "heart_disease_cleaned.csv"), index=False)

    return df_clean


def build_preprocessing_pipeline() -> Pipeline:
    """Create an unfitted scikit-learn preprocessing pipeline."""
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERICAL_COLS),
            ("cat", categorical_transformer, CATEGORICAL_COLS),
        ]
    )

    return Pipeline(steps=[("preprocessor", preprocessor)])


def prepare_and_save_artifacts(
    processed_dir: str = "data/processed",
    model_dir: str = "models",
    random_state: int = 42,
) -> None:
    """Split data (70/15/15), fit preprocessor on train only, and save artifacts."""
    os.makedirs(processed_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    df = load_and_clean_data(processed_dir=processed_dir)
    X = df.drop(columns=["target"])
    y = df["target"]

    # 70% train, 15% validation, 15% test (stratified)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=random_state, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=random_state, stratify=y_temp
    )

    # Fit preprocessor ONLY on training data to prevent data leakage
    pipeline = build_preprocessing_pipeline()
    pipeline.fit(X_train)
    joblib.dump(pipeline, os.path.join(model_dir, "preprocessor.joblib"))

    # Save exact splits for Member 2 and Member 3
    for name, X_split, y_split in [
        ("train", X_train, y_train),
        ("val", X_val, y_val),
        ("test", X_test, y_test),
    ]:
        split_df = X_split.copy()
        split_df["target"] = y_split
        split_df.to_csv(os.path.join(processed_dir, f"{name}.csv"), index=False)

    print(f"Saved preprocessor to {model_dir}/preprocessor.joblib")
    print(f"Splits saved — Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")


if __name__ == "__main__":
    prepare_and_save_artifacts()
