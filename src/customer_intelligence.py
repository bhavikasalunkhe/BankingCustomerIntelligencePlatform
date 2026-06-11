from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


DEFAULT_FEATURE_COLUMNS = [
    "CreditScore",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
    "Geography_Germany",
    "Geography_Spain",
    "Gender_Male",
]

RAW_REQUIRED_COLUMNS = {
    "CreditScore",
    "Geography",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
}

DROP_COLUMNS = ["RowNumber", "CustomerId", "Surname", "Exited", "Cluster"]


@dataclass(frozen=True)
class SchemaValidation:
    is_valid: bool
    schema_type: str
    missing_columns: tuple[str, ...]


def get_feature_columns(model: object | None = None) -> list[str]:
    """Return the feature order expected by the trained model."""
    if model is not None and hasattr(model, "feature_names_in_"):
        return [str(column) for column in model.feature_names_in_]
    return DEFAULT_FEATURE_COLUMNS.copy()


def validate_customer_columns(
    df: pd.DataFrame,
    feature_columns: Iterable[str] | None = None,
) -> SchemaValidation:
    """Validate raw or already-encoded customer data."""
    expected_features = tuple(feature_columns or DEFAULT_FEATURE_COLUMNS)
    available_columns = set(df.columns)

    encoded_missing = tuple(
        column for column in expected_features if column not in available_columns
    )
    raw_missing = tuple(
        column for column in RAW_REQUIRED_COLUMNS if column not in available_columns
    )

    if not encoded_missing:
        return SchemaValidation(True, "encoded", ())

    if not raw_missing:
        return SchemaValidation(True, "raw", ())

    if len(raw_missing) <= len(encoded_missing):
        return SchemaValidation(False, "raw", tuple(sorted(raw_missing)))

    return SchemaValidation(False, "encoded", tuple(sorted(encoded_missing)))


def prepare_customer_features(
    df: pd.DataFrame,
    feature_columns: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Prepare raw or encoded customer rows for model prediction."""
    expected_features = list(feature_columns or DEFAULT_FEATURE_COLUMNS)
    validation = validate_customer_columns(df, expected_features)

    if not validation.is_valid:
        missing = ", ".join(validation.missing_columns)
        raise ValueError(f"Missing required columns: {missing}")

    features = df.copy()
    features = features.drop(columns=DROP_COLUMNS, errors="ignore")

    if validation.schema_type == "raw":
        features = pd.get_dummies(
            features,
            columns=["Geography", "Gender"],
            drop_first=True,
        )

    features = features.reindex(columns=expected_features, fill_value=0)

    bool_columns = features.select_dtypes(include=["bool"]).columns
    if len(bool_columns) > 0:
        features[bool_columns] = features[bool_columns].astype(int)

    for column in features.columns:
        features[column] = pd.to_numeric(features[column], errors="coerce")

    invalid_columns = [
        column for column in features.columns if features[column].isna().any()
    ]
    if invalid_columns:
        invalid = ", ".join(invalid_columns)
        raise ValueError(f"Non-numeric or blank values found in: {invalid}")

    return features


def classify_churn_risk(probability: float) -> str:
    if probability >= 0.70:
        return "High Risk"
    if probability >= 0.30:
        return "Medium Risk"
    return "Low Risk"


def score_customers(
    model: object,
    df: pd.DataFrame,
    feature_columns: Iterable[str] | None = None,
    decision_threshold: float = 0.50,
) -> pd.DataFrame:
    """Add churn probability, model prediction, and risk band to customers."""
    features = prepare_customer_features(df, feature_columns)
    probabilities = model.predict_proba(features)[:, 1]

    scored = df.copy()
    scored["ChurnProbability"] = probabilities
    scored["Prediction"] = (probabilities >= decision_threshold).astype(int)
    scored["ChurnRiskLevel"] = [
        classify_churn_risk(float(probability)) for probability in probabilities
    ]
    return scored


def evaluate_predictions(
    y_true: pd.Series | np.ndarray,
    probabilities: pd.Series | np.ndarray,
    threshold: float = 0.50,
) -> dict[str, object]:
    predictions = (np.asarray(probabilities) >= threshold).astype(int)

    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "confusion_matrix": confusion_matrix(y_true, predictions).tolist(),
    }


def add_credit_risk(scored_df: pd.DataFrame) -> pd.DataFrame:
    """Create a transparent credit-risk proxy score for dashboard triage."""
    risk_df = scored_df.copy()

    credit_component = 1 - (
        (risk_df["CreditScore"].clip(300, 900) - 300) / 600
    )
    balance_component = risk_df["Balance"].rank(pct=True).fillna(0)
    churn_component = risk_df.get("ChurnProbability", 0)
    inactive_component = 1 - risk_df["IsActiveMember"].clip(0, 1)
    product_stress = (risk_df["NumOfProducts"] >= 3).astype(float)

    risk_score = (
        0.45 * credit_component
        + 0.20 * balance_component
        + 0.20 * churn_component
        + 0.10 * inactive_component
        + 0.05 * product_stress
    )

    risk_df["CreditRiskScore"] = (risk_score * 100).round(1)
    risk_df["CreditRiskLevel"] = np.select(
        [
            risk_df["CreditRiskScore"] >= 60,
            risk_df["CreditRiskScore"] >= 35,
        ],
        ["High Risk", "Medium Risk"],
        default="Low Risk",
    )
    return risk_df


def calculate_business_impact(
    scored_df: pd.DataFrame,
    annual_customer_value: float,
    retention_cost: float,
    expected_save_rate: float,
    high_risk_threshold: float = 0.70,
) -> dict[str, float]:
    high_risk_customers = scored_df[
        scored_df["ChurnProbability"] >= high_risk_threshold
    ]
    customer_count = float(len(high_risk_customers))
    revenue_at_risk = customer_count * annual_customer_value
    campaign_cost = customer_count * retention_cost
    expected_saved_value = revenue_at_risk * expected_save_rate

    return {
        "high_risk_customers": customer_count,
        "revenue_at_risk": revenue_at_risk,
        "campaign_cost": campaign_cost,
        "expected_saved_value": expected_saved_value,
        "net_opportunity": expected_saved_value - campaign_cost,
    }


def recommend_retention_actions(probability: float, customer: pd.Series) -> list[str]:
    actions: list[str] = []

    if probability >= 0.70:
        actions.append("Relationship manager outreach within 48 hours")
        actions.append("Personalized retention offer")
    elif probability >= 0.30:
        actions.append("Monitor engagement and recent transactions")
        actions.append("Send targeted product education")
    else:
        actions.append("Maintain regular engagement")
        actions.append("Consider cross-sell offer")

    if int(customer.get("IsActiveMember", 1)) == 0:
        actions.append("Digital reactivation campaign")

    if int(customer.get("NumOfProducts", 1)) <= 1:
        actions.append("Bundled product recommendation")

    return actions


def recommend_product(profile: dict[str, float | int | str]) -> dict[str, str]:
    age = float(profile.get("Age", 0))
    balance = float(profile.get("Balance", 0))
    products = int(profile.get("NumOfProducts", 1))
    active = int(profile.get("IsActiveMember", 1))
    churn_probability = float(profile.get("ChurnProbability", 0))
    segment = str(profile.get("Segment", ""))

    if churn_probability >= 0.70:
        offer = "Retention Loyalty Bundle"
        reason = "High churn probability requires a retention-first offer."
    elif age >= 60:
        offer = "Retirement Planning Product"
        reason = "Senior customers are better matched to retirement planning."
    elif balance >= 100000:
        offer = "Investment Portfolio"
        reason = "High-balance customers are suitable for wealth products."
    elif products <= 1:
        offer = "Current Account Plus Bundle"
        reason = "Single-product customers are strong cross-sell candidates."
    elif active == 0:
        offer = "Digital Banking Engagement Offer"
        reason = "Inactive customers need a low-friction reactivation product."
    elif "Premium" in segment:
        offer = "Priority Banking Upgrade"
        reason = "Premium customers can benefit from high-touch services."
    else:
        offer = "Savings Account Upgrade"
        reason = "The customer is stable and suitable for a low-risk offer."

    return {"offer": offer, "reason": reason}
