# Model Interpretability Report

## 1. Purpose
To make heart disease risk predictions transparent for non-technical users, this report summarizes which clinical indicators drive the final model globally (across the held-out test set) and locally (for each individual submission inside the web application). All evaluation metrics and plots were generated in `notebooks/03_Evaluation.ipynb`.

## 2. Interpretability Methodology
- **Global Feature Importance:** Extracted from `models/final_model.joblib` (`Logistic Regression (Baseline)`) using **Absolute Logistic Regression Coefficients** and aggregated from encoded columns back to the 13 original UCI Cleveland clinical features.
- **SHAP (SHapley Additive exPlanations):** Computed on the untouched held-out test set (`data/processed/test.csv`, $n = 46$) to measure both magnitude (mean `|SHAP|`) and risk direction.
- **Per-Prediction App Explanation:** For every user submission in `app/app.py`, the app computes and displays the **Top 3 contributing features** and indicates whether each value increased or decreased the predicted risk.

## 3. Held-Out Test Performance Summary
- **Selected Model:** `Logistic Regression (Baseline)` (`baseline_logistic_regression.joblib`, packaged as `models/final_model.joblib`)
- **Test Samples:** 46 (25 No Disease / 21 Heart Disease)
- **Accuracy:** 0.8913 (89.13%)
- **Precision (Macro):** 0.8902 (89.02%)
- **Recall (Macro):** 0.8924 (89.24%)
- **F1-Score (Macro):** 0.8908 (89.08%)
- **ROC-AUC (Binary):** 0.9638

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **0 — Low Risk (No Disease)** | 0.9167 | 0.8800 | 0.8980 | 25 |
| **1 — High Risk (Heart Disease)** | 0.8636 | 0.9048 | 0.8837 | 21 |

## 4. Top 5 Features Contributing to Prediction
Both **Absolute Logistic Regression Coefficients** and **Mean `|SHAP|`** identify the exact same five most influential clinical predictors (`ca`, `cp`, `thal`, `sex`, and `slope`), confirming strong agreement between coefficient-based and SHAP-based explanations (with `sex` and `thal` swapping 3rd and 4th place under SHAP).

![Top 5 Features Contributing to Prediction](../results/figures/08_top5_feature_importance.png)

![SHAP Feature Impact Summary](../results/figures/09_shap_summary.png)

| Rank | Feature | Importance Score (|Coef|) | Mean `|SHAP|` | Clinical Meaning | Typical Risk Interpretation |
| :---: | :--- | :---: | :---: | :--- | :--- |
| 1 | `ca` | 2.6912 | 0.8797 | Number of major vessels colored by fluoroscopy (0–3) | Stronger risk predictor overall; having 1–3 colored vessels sharply increases predicted risk, while `ca = 0` pushes predictions toward Low Risk. |
| 2 | `cp` | 2.3456 | 0.8073 | Chest pain type (1: typical angina, 2: atypical angina, 3: non-anginal pain, 4: asymptomatic) | Asymptomatic chest pain (`cp = 4`) strongly elevates predicted heart disease risk compared to non-asymptomatic presentations. |
| 3 | `thal` | 1.5173 | 0.6152 | Thalassemia stress-test result (3: normal, 6: fixed defect, 7: reversible defect) | Abnormal defects—especially reversible defect (`thal = 7`)—push risk higher, whereas normal blood flow (`thal = 3`) lowers predicted risk. |
| 4 | `sex` | 1.3259 | 0.6318 | Biological sex (0: female, 1: male) | Male patients (`sex = 1`) carry a higher baseline predicted probability in the 1988 Cleveland cohort. |
| 5 | `slope` | 0.8378 | 0.3805 | Slope of the peak exercise ST segment (1: upsloping, 2: flat, 3: downsloping) | Flat (`slope = 2`) or abnormal ST slopes increase predicted risk relative to normal upsloping responses. |

## 5. Error Analysis Summary
- **Total Misclassified Cases:** 5 out of 46 (10.87% error rate)
- **False Positives (Healthy predicted as High Risk):** 3 (6.52% of test set)
- **False Negatives (Heart Disease predicted as Low Risk):** 2 (4.35% of test set)

| Case | Age | Sex | `cp` | `trestbps` | `thalach` | `exang` | `oldpeak` | `ca` | `thal` | Actual | Predicted | Prob | Error Type |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | 62 | 1 | 3 | 130 | 146 | 0 | 1.8 | 3.0 | 7.0 | 0 | 1 | 0.8171 | False Positive |
| 2 | 60 | 1 | 3 | 140 | 155 | 0 | 3.0 | 0.0 | 3.0 | 1 | 0 | 0.1951 | False Negative |
| 3 | 66 | 1 | 4 | 160 | 138 | 0 | 2.3 | 0.0 | 6.0 | 0 | 1 | 0.6454 | False Positive |
| 4 | 51 | 1 | 3 | 94 | 154 | 1 | 0.0 | 1.0 | 7.0 | 0 | 1 | 0.5433 | False Positive |
| 5 | 40 | 1 | 4 | 152 | 181 | 0 | 0.0 | 0.0 | 7.0 | 1 | 0 | 0.4782 | False Negative |

- **Observed Patterns:**
  - **All 5 errors occurred in male patients (`sex = 1`)** with normal fasting blood sugar (`fbs = 0`).
  - **False Negatives ($n = 2$):** Both missed heart-disease patients had **`ca = 0.0`** (the #1 weighted feature), no exercise-induced angina (`exang = 0`), and relatively high maximum heart rates (`thalach` of 155 and 181 bpm, mean 168.0 bpm) despite elevated resting blood pressure (`trestbps` of 140 and 152 mm Hg). One case (age 40, `cp = 4`, `thal = 7.0`) was a borderline miss at **0.4782** probability (just below the 0.50 cutoff), while the other (age 60, `oldpeak = 3.0`) scored low (**0.1951**) because normal `ca = 0.0` and `thal = 3.0` outweighed high ST depression.
  - **False Positives ($n = 3$):** All three healthy patients flagged as High Risk were older/middle-aged males (ages 51–66, mean 59.7 years) exhibiting **abnormal thalassemia defects (`thal = 6.0` or `7.0`)** combined with other top-ranked risk signals—such as colored vessels (`ca = 3.0`, prob 0.8171; `ca = 1.0` with `exang = 1`, borderline prob 0.5433) or asymptomatic chest pain with elevated blood pressure and ST depression (`cp = 4`, `trestbps = 160`, `oldpeak = 2.3`, prob 0.6454).
  - **Screening Takeaway:** The model achieved **90.48% recall** on the Heart Disease class (catching 19 of 21 positive cases), keeping the more dangerous False Negatives low (2 cases). Adjusting the decision threshold slightly below 0.50 (e.g., 0.45) would catch the borderline False Negative (prob 0.4782) at the potential cost of additional False Positives.

## 6. Educational Limitation
Feature attributions explain *how the statistical model produced its risk score* using the 1988 UCI Cleveland dataset (303 records). Because Logistic Regression relies heavily on linear combinations of the top clinical indicators (`ca`, `cp`, `thal`, `sex`, `slope`), atypical profiles (such as heart disease patients with `ca = 0`) can still be misclassified. Predictions are strictly for educational awareness and must not be used for clinical diagnosis or treatment decisions.