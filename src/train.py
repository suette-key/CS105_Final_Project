import argparse
import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC


def evaluate_model(name, model, X_val, y_val, cv_roc_auc):
    y_pred = model.predict(X_val)
    y_proba = model.predict_proba(X_val)[:, 1]
    return {
        "Model": name,
        "CV_ROC_AUC": cv_roc_auc,
        "Accuracy": accuracy_score(y_val, y_pred),
        "Precision": precision_score(y_val, y_pred, average="macro"),
        "Recall": recall_score(y_val, y_pred, average="macro"),
        "F1_Score": f1_score(y_val, y_pred, average="macro"),
        "ROC_AUC": roc_auc_score(y_val, y_proba),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Train and compare ML models for UCI Heart Disease prediction."
    )
    parser.add_argument("--data-dir", type=str, default="data/processed")
    parser.add_argument("--models-dir", type=str, default="models")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.models_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    # Load train and validation data only (keep test.csv untouched)
    train_df = pd.read_csv(os.path.join(args.data_dir, "train.csv"))
    val_df = pd.read_csv(os.path.join(args.data_dir, "val.csv"))
    preprocessor = joblib.load(os.path.join(args.models_dir, "preprocessor.joblib"))

    target_col = train_df.columns[-1]
    X_train, y_train = train_df.drop(columns=[target_col]), train_df[target_col]
    X_val, y_val = val_df.drop(columns=[target_col]), val_df[target_col]

    results = []

    # 1. Baseline: Logistic Regression
    lr_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(random_state=args.random_state)),
    ])
    lr_cv = cross_val_score(lr_pipeline, X_train, y_train, cv=5, scoring="roc_auc").mean()
    lr_pipeline.fit(X_train, y_train)
    joblib.dump(lr_pipeline, os.path.join(args.models_dir, "baseline_logistic_regression.joblib"))
    results.append(evaluate_model("Logistic Regression (Baseline)", lr_pipeline, X_val, y_val, lr_cv))

    # 2. Random Forest with 5-Fold GridSearchCV
    rf_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(random_state=args.random_state)),
    ])
    rf_grid = GridSearchCV(
        rf_pipeline,
        param_grid={
            "classifier__n_estimators": [50, 100, 200],
            "classifier__max_depth": [None, 5, 10],
            "classifier__min_samples_split": [2, 5, 10],
        },
        cv=5,
        scoring="roc_auc",
        n_jobs=-1,
    )
    rf_grid.fit(X_train, y_train)
    joblib.dump(rf_grid.best_estimator_, os.path.join(args.models_dir, "random_forest.joblib"))
    results.append(evaluate_model("Random Forest (Tuned)", rf_grid.best_estimator_, X_val, y_val, rf_grid.best_score_))

    # 3. SVM with 5-Fold GridSearchCV
    svm_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", SVC(probability=True, random_state=args.random_state)),
    ])
    svm_grid = GridSearchCV(
        svm_pipeline,
        param_grid={
            "classifier__C": [0.1, 1, 10],
            "classifier__kernel": ["linear", "rbf"],
            "classifier__gamma": ["scale", "auto"],
        },
        cv=5,
        scoring="roc_auc",
        n_jobs=-1,
    )
    svm_grid.fit(X_train, y_train)
    joblib.dump(svm_grid.best_estimator_, os.path.join(args.models_dir, "svm.joblib"))
    results.append(evaluate_model("SVM (Tuned)", svm_grid.best_estimator_, X_val, y_val, svm_grid.best_score_))

    # Save comparison table
    comparison_df = pd.DataFrame(results).sort_values(by="ROC_AUC", ascending=False).reset_index(drop=True)
    comparison_path = os.path.join(args.results_dir, "model_comparison.csv")
    comparison_df.to_csv(comparison_path, index=False)

    print("Training complete. Model comparison:")
    print(comparison_df.to_string(index=False))


if __name__ == "__main__":
    main()