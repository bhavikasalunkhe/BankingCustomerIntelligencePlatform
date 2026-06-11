# Model Card: Customer Churn Prediction

## Model Purpose

The model predicts the probability that a banking customer will leave the bank. It supports retention prioritisation, business impact estimation, customer segmentation analysis, and product recommendation workflows.

## Intended Use

This model is intended for educational, portfolio, and decision-support demonstration use. It can help analysts identify churn risk patterns and explore retention strategies.

It should not be used as an automated decisioning system for real customers without governance, fairness testing, monitoring, and approval from domain experts.

## Dataset

The model uses the Bank Customer Churn dataset with 10,000 rows and the following main features:

- Credit score
- Geography
- Gender
- Age
- Tenure
- Balance
- Number of products
- Credit card ownership
- Active membership status
- Estimated salary

The target variable is `Exited`.

## Model

The deployed model is an XGBoost classifier saved at:

```text
models/xgb_churn_model.pkl
```

The dashboard also trains Logistic Regression and Random Forest models for comparison.

## Performance

Current XGBoost holdout performance:

| Metric | Value |
| --- | ---: |
| Accuracy | 0.8675 |
| Precision | about 0.74 |
| Recall | about 0.50 |
| F1-score | about 0.60 |
| ROC-AUC | about 0.87 |

Recall is moderate, so the best decision threshold depends on the business objective. If the bank wants to catch more churners, it may choose a lower threshold and accept more false positives.

## Explainability

The dashboard uses SHAP TreeExplainer when available. It shows:

- global feature importance
- individual customer-level drivers

If SHAP is unavailable, the dashboard falls back to model feature importance.

## Limitations

- The dataset is static and may not represent current banking behaviour.
- The model does not include transaction history, complaints, customer service activity, or product usage over time.
- Credit risk in the dashboard is a transparent triage score, not a regulated credit decision model.
- The product recommendation engine is rule-based, not trained on historical product acceptance.
- Model performance should be retested before any deployment on new data.

## Fairness and Ethics

The model includes `Gender` and `Geography`. These features can introduce bias or proxy bias. Before real-world use, the project should include:

- performance by gender
- performance by geography
- false positive and false negative rates by group
- review of whether sensitive features should be removed
- human approval before customer actions

## Monitoring Recommendations

If deployed beyond demonstration, monitor:

- prediction distribution
- churn rate drift
- feature drift
- precision and recall on new labelled data
- fairness metrics by demographic group
- customer outcome after retention offers
