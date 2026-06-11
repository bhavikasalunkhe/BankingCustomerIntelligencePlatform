# 🏦 Banking Customer Intelligence Platform

An end to end AI powered banking analytics platform developed as part of my MSc Data Science project.

## Overview

The Banking Customer Intelligence Platform helps banks:

- Predict customer churn
- Assess customer risk
- Compare machine learning models
- Explain predictions using SHAP
- Segment customers
- Recommend banking products

Built using Python, Streamlit, XGBoost and Machine Learning.

---

## Features

### Customer Churn Prediction

Predicts whether a customer is likely to leave the bank.

### Machine Learning Model Comparison

Compares:

- Logistic Regression
- Random Forest
- XGBoost

### Explainable AI (SHAP)

Provides transparency into model decisions.

### Customer Segmentation

Groups customers into meaningful business segments.

### Credit Risk Analysis

Identifies high risk customers.

### Product Recommendation Engine

Recommends suitable banking products.

### Bulk Prediction

Upload customer data and predict churn at scale.

---

## Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Plotly
- Scikit Learn
- XGBoost
- SHAP

---

## Dataset

Bank Customer Churn Dataset

10,000 customer records including:

- Age
- Credit Score
- Balance
- Geography
- Products
- Salary
- Customer Exit Status

---

## Results

Best Performing Model:

**XGBoost**

Accuracy: **86.75%**

---
## Live Demo

https://bankingcustomerintelligenceplatform.streamlit.app

## Author

Bhavika Salunkhe
MSc Data Science
University of Bristol

---

## Run Locally
# Streamlit Dashboard

Run the dashboard from the project root:

```bash
streamlit run dashboard/app.py
```

The dashboard includes:

- executive churn and business-impact overview
- individual churn prediction
- model comparison and threshold tuning
- SHAP explainability
- customer segmentation
- credit-risk triage
- product recommendations
- bulk CSV scoring

See the main [README](../README.md) and [deployment guide](../docs/DEPLOYMENT.md) for full setup and deployment instructions.
