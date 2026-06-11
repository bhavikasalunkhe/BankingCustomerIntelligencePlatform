# Deployment Guide

This guide takes the project from a clean local setup to deployment.

## 1. Local Setup

From the project root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Run the smoke test:

```bash
python scripts/smoke_test.py
```

Start the dashboard:

```bash
streamlit run dashboard/app.py
```

Open:

```text
http://localhost:8501
```

## 2. Optional Retraining

To rebuild models from the raw dataset:

```bash
python src/train_models.py
```

For a recall-focused retention version:

```bash
python src/train_models.py --strategy balanced
```

This saves:

```text
models/logistic_regression.pkl
models/random_forest.pkl
models/xgboost.pkl
models/xgb_churn_model.pkl
models/model_metrics.csv
models/model_metrics.json
```

Run the smoke test again after retraining:

```bash
python scripts/smoke_test.py
```

## 3. Streamlit Cloud Deployment

1. Push the project to GitHub.
2. Go to Streamlit Cloud.
3. Create a new app from the GitHub repository.
4. Set the main file path to:

```text
dashboard/app.py
```

5. Use Python 3.11 if Streamlit Cloud asks for a runtime.
6. Confirm that `requirements.txt`, `models/xgb_churn_model.pkl`, and the `data/` folder are committed.
7. Deploy the app.

After deployment, check:

- Home page loads without errors.
- Churn prediction returns a probability.
- Models page shows metrics and threshold tuning.
- SHAP page shows feature importance.
- Credit Risk page opens from the sidebar.
- Bulk prediction works with `sample_customers.csv`.

## 4. Docker Deployment

Build the image:

```bash
docker build -t banking-customer-intelligence .
```

Run the container:

```bash
docker run -p 8501:8501 banking-customer-intelligence
```

Open:

```text
http://localhost:8501
```

## 5. Production Notes

For a real banking environment, add:

- authentication
- audit logging
- model monitoring
- data drift detection
- fairness checks by gender and geography
- secure handling of customer identifiers
- approval workflow before retention actions are applied
