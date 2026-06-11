# Banking Customer Intelligence Platform

An end-to-end banking analytics and machine learning application for customer churn prediction, explainable AI, customer segmentation, credit-risk triage, product recommendations, and bulk scoring.

The project was developed as an MSc Data Science portfolio project and is built with Python, Streamlit, scikit-learn, XGBoost, SHAP, pandas, and Plotly.

## Business Goal

Banks need to identify customers who are likely to leave, understand why they may leave, and decide which customers should receive retention action first. This platform turns a customer churn model into an interactive decision-support dashboard for business users.

## Key Features

- Churn probability prediction for individual customers
- Bulk churn scoring from uploaded CSV files
- CSV schema validation for raw and encoded customer files
- Model comparison across Logistic Regression, Random Forest, and XGBoost
- Threshold tuning with precision, recall, F1, ROC-AUC, and confusion matrix
- SHAP-based global and individual model explanations
- Customer segmentation dashboard with business actions
- Credit-risk triage score for prioritising customers
- Business impact calculator for revenue at risk and retention ROI
- Product recommendation engine using churn risk, profile, and segment
- Reproducible training script, smoke test, Dockerfile, and deployment guide

## Project Structure

```text
.
├── dashboard/
│   └── app.py                     # Streamlit application
├── data/
│   ├── raw/Churn_Modelling.csv    # Original customer churn dataset
│   └── processed/customer_segments.csv
├── docs/
│   ├── DEPLOYMENT.md              # Local, Streamlit Cloud, and Docker deployment
│   └── MODEL_CARD.md              # Model purpose, metrics, limitations, ethics
├── models/
│   ├── xgb_churn_model.pkl        # Current production churn model
│   └── scaler.pkl
├── notebooks/                     # EDA, modelling, SHAP, segmentation, dashboard work
├── scripts/
│   └── smoke_test.py              # Basic project validation
├── src/
│   ├── customer_intelligence.py   # Reusable analytics and validation logic
│   └── train_models.py            # Reproducible model training script
├── Dockerfile
├── requirements.txt
└── sample_customers.csv
```

## Dataset

The project uses the Bank Customer Churn dataset with 10,000 customer records. Important columns include:

- `CreditScore`
- `Geography`
- `Gender`
- `Age`
- `Tenure`
- `Balance`
- `NumOfProducts`
- `HasCrCard`
- `IsActiveMember`
- `EstimatedSalary`
- `Exited`

The target variable is `Exited`, where `1` means the customer left the bank and `0` means the customer stayed.

## Current Model

The deployed churn model is an XGBoost classifier.

Current holdout performance:

- Accuracy: 86.75%
- ROC-AUC: about 0.87
- Precision: about 0.74
- Recall: about 0.50
- F1-score: about 0.60

<<<<<<< HEAD
Accuracy: **86.75%**

---

## Author
Bhavika Salunkhe
MSc Data Science
University of Bristol

---
=======
Accuracy is not the only decision metric. The dashboard includes threshold tuning because banks may prefer higher recall when the goal is to catch more potential churners.
>>>>>>> 1ea445a (Major upgrade: business impact analysis, SHAP, bulk prediction validation, credit risk triage, deployment support)

## Run Locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/smoke_test.py
streamlit run dashboard/app.py
```

Open the local Streamlit URL shown in the terminal, usually:

```text
http://localhost:8501
```

## Retrain Models

```bash
python src/train_models.py
```

This trains Logistic Regression, Random Forest, and XGBoost models, saves model files in `models/`, and writes model metrics to:

- `models/model_metrics.csv`
- `models/model_metrics.json`

For a recall-focused retention model, run:

```bash
python src/train_models.py --strategy balanced
```

## Bulk Prediction Format

The dashboard accepts either raw customer columns:

```text
CreditScore, Geography, Gender, Age, Tenure, Balance, NumOfProducts,
HasCrCard, IsActiveMember, EstimatedSalary
```

Or encoded model-ready columns like `sample_customers.csv`:

```text
CreditScore, Age, Tenure, Balance, NumOfProducts, HasCrCard,
IsActiveMember, EstimatedSalary, Geography_Germany, Geography_Spain, Gender_Male
```

## Deployment

See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for:

- local setup
- Streamlit Cloud deployment
- Docker build and run commands
- post-deployment validation checklist

## Responsible AI Notes

The model uses `Gender` and `Geography`, so fairness should be reviewed before any real banking use. The model is suitable for educational and portfolio demonstration purposes, not automatic customer decisioning.

See [docs/MODEL_CARD.md](docs/MODEL_CARD.md) for model limitations, ethical considerations, and intended use.

## Author

Bhavika Salunkhe  
MSc Data Science  
University of Bristol
