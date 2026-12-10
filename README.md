# CrediWise — Credit Risk Intelligence Dashboard

## Features
- CSV upload with configurable binary target and positive class
- Synthetic demo dataset; optional UCI Statlog German Credit historical benchmark
- Data overview, missing values and duplicate checks
- Logistic Regression, Decision Tree and Random Forest comparison
- Accuracy, precision, recall, F1 and ROC-AUC
- Individual applicant prediction interface
- Permutation feature importance
- Group fairness diagnostics: selection-rate gap and true-positive-rate gap
- Selected protected attribute is excluded from model predictors

## Windows / PowerShell setup
```powershell
py -3.10 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```
If the launcher does not detect Python 3.10:
```powershell
& "C:\Users\Admin\AppData\Local\Programs\Python\Python310\python.exe" -m venv venv
```

## Dataset use
The included `sample_credit_data.csv` is synthetic and only for interface testing.
For UCI German Credit, choose that option in the sidebar, target `class`, positive
value `1` (good credit). Internet is needed to fetch it through `ucimlrepo`.
For an uploaded CSV, specify the binary target and positive class. Numeric and
categorical predictors are handled automatically.

## Responsible-use warning
This is an educational prototype, not a validated underwriting system. UCI German
Credit is a historical benchmark and may not represent current populations or
markets. Do not use this app to approve, deny, price, or rank real applicants.
Fairness metrics are descriptive diagnostics, not certification. Production use
requires legal review, representative data, robust validation, privacy/security,
monitoring, appeal mechanisms and meaningful human oversight. Do not upload
identifiable or sensitive personal data.

Permutation importance measures predictive reliance, not causality. The prediction
threshold is 0.50 by default and is not a lending policy threshold.
