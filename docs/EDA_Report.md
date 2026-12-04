# Exploratory Data Analysis & Preprocessing Report

## 1. Dataset Source & APA 7th Citation
* **Dataset:** UCI Heart Disease Dataset (Cleveland subset, `id=45`) — 303 patient records, 13 clinical features, and binary target (`0` = no heart disease, `1` = heart disease present).
* **Citation:** Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). *Heart Disease* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X

## 2. Key EDA Findings
* **Class Balance:** Out of 303 records, 164 (54.1%) have no heart disease (`target = 0`) and 139 (45.9%) have heart disease (`target = 1`), representing a well-balanced binary classification target.
* **Missing Values:** Only two categorical features contain missing values: `ca` (4 missing) and `thal` (2 missing), accounting for less than 2% of total rows.
* **Clinical Patterns:**
  * **Chest Pain (`cp`):** Asymptomatic chest pain (`cp = 4`) shows the highest proportion of heart disease cases compared to typical/atypical angina.
  * **Maximum Heart Rate (`thalach`):** Patients with heart disease exhibit a noticeably lower median maximum heart rate (`thalach`) and higher ST depression (`oldpeak`).
  * **Age & Sex:** Disease prevalence increases with age (peaking between ages 55–65) and is higher among male patients (`sex = 1`) in this cohort.

## 3. Preprocessing & Splitting Strategy
* **Missing Value Imputation:** Median imputation for continuous features and most-frequent (mode) imputation for categorical features preserves all 303 rows in a small dataset without distortion from outliers.
* **Encoding & Scaling:** Categorical features (`sex`, `cp`, `fbs`, `restecg`, `exang`, `slope`, `ca`, `thal`) are one-hot encoded (`handle_unknown="ignore"`). Continuous features (`age`, `trestbps`, `chol`, `thalach`, `oldpeak`) are standardized with `StandardScaler` so linear and distance-based models (Logistic Regression, SVM) converge properly.
* **Data Splitting & Leakage Prevention:** Stratified 70/15/15 split (`random_state=42`) yielding 212 training, 45 validation, and 46 test rows. `models/preprocessor.joblib` is fitted **exclusively** on `X_train`.
