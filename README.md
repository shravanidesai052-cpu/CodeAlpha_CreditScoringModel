# CrediWise – Credit Risk Dashboard

An interactive machine learning dashboard for exploring credit risk, comparing classification models, predicting applicant creditworthiness, and examining model explainability and fairness.

## 📌 Project Overview

CrediWise is a Python-based credit risk analysis project built using Streamlit and Scikit-learn.

It provides an interactive interface to:
- Explore credit datasets.
- Train and compare machine learning models.
- Predict creditworthiness for a sample applicant.
- Understand feature importance.
- Examine fairness metrics across selected groups.
- Check dataset quality.

> **Disclaimer:** This is an educational machine learning prototype, not a real-world lending or loan approval system. Predictions and metrics must not be used to make actual lending decisions.

## 📸 Screenshots

### 1. Dashboard Home
![CrediWise Home](screenshots/home.png)

### 2. Model Comparison
Compare Logistic Regression, Random Forest, and Decision Tree using classification metrics.

![Model Comparison](screenshots/model-comparison.png)

### 3. Applicant Prediction
Enter applicant information and explore the model's predicted creditworthiness probability.

![Applicant Prediction](screenshots/applicant-prediction.png)

### 4. Model Explainability
Explore permutation feature importance to understand which features influence model performance.

![Explainability](screenshots/explainability.png)

### 5. Fairness Audit
Examine selection rates and true positive rates across selected demographic groups.

![Fairness Audit](screenshots/fairness-audit.png)

### 6. Data Quality
Inspect dataset characteristics, missing values, duplicates, and target distribution.

![Data Quality](screenshots/data-quality.png)

## ✨ Features

- **Multiple datasets:** Use the sample dataset, upload a CSV, or load the UCI German Credit dataset.
- **Model comparison:** Compare Logistic Regression, Random Forest, and Decision Tree.
- **Performance metrics:** Accuracy, precision, recall, F1-score, and ROC-AUC.
- **Applicant prediction:** Explore predictions for manually entered applicant details.
- **Explainability:** View permutation feature importance.
- **Fairness analysis:** Examine group-level selection rates and true positive rates.
- **Data quality checks:** Inspect missing values, duplicates, and class distribution.
- **Interactive dashboard:** Navigate the application through Streamlit.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Streamlit | Interactive dashboard |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| Matplotlib | Data visualization |
| UCI ML Repository | Optional benchmark dataset |

## 🤖 Machine Learning Models

1. Logistic Regression
2. Random Forest Classifier
3. Decision Tree Classifier

Models are compared using standard classification metrics. Results depend on the selected dataset, preprocessing, and train/test split.

## 📂 Project Structure

```text
crediwise_credit_risk_dashboard/
│
├── app.py                  # Streamlit application
├── model_utils.py          # Model training and evaluation
├── data_loader.py          # Dataset loading utilities
├── sample_credit_data.csv  # Sample demonstration dataset
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation
│
└── screenshots/            # Dashboard screenshots
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/CrediWise-Credit-Risk-Dashboard.git
```

### 2. Navigate to the project folder

```bash
cd CrediWise-Credit-Risk-Dashboard
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 6. Run the application

```bash
python -m streamlit run app.py
```

The dashboard will open in your browser, usually at:

```text
http://localhost:8501
```

## 📊 Evaluation Metrics

| Metric | Meaning |
|---|---|
| Accuracy | Overall proportion of correct predictions |
| Precision | Proportion of positive predictions that are correct |
| Recall | Proportion of actual positive cases identified |
| F1-score | Harmonic mean of precision and recall |
| ROC-AUC | Ability to distinguish between the two classes |

Results displayed in the dashboard are dataset-specific demonstration results, not evidence of real-world lending performance.

## ⚖️ Fairness and Responsible Use

The fairness audit is intended for educational analysis. Group-level metrics can be unstable when groups contain few records.

Real-world credit scoring requires:
- Representative and validated data.
- Appropriate fairness testing.
- Privacy and security controls.
- Legal and regulatory review.
- Human oversight and monitoring.

Feature importance does not establish causation, and fairness metrics do not certify a model as unbiased.

## 🚀 Future Improvements

- Add cross-validation and hyperparameter tuning.
- Improve fairness analysis for different demographic groups.
- Add interactive ROC and precision-recall curves.
- Add model export and prediction history.
- Improve dashboard visualizations.
- Deploy the application online.

## 👩‍💻 Author

**Your Name**

Third-Year Computer Science Engineering (AIML) Student

## 📄 License

This project is intended for educational and learning purposes. Add a suitable open-source license if you want others to reuse the code.
