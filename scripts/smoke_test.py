
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.customer_intelligence import (  # noqa: E402
    add_credit_risk,
    calculate_business_impact,
    evaluate_predictions,
    get_feature_columns,
    prepare_customer_features,
    score_customers,
    validate_customer_columns,
)


def main() -> None:
    model = joblib.load(ROOT_DIR / "models" / "xgb_churn_model.pkl")
    raw = pd.read_csv(ROOT_DIR / "data" / "raw" / "Churn_Modelling.csv")
    sample = pd.read_csv(ROOT_DIR / "sample_customers.csv")
    feature_columns = get_feature_columns(model)

    raw_validation = validate_customer_columns(raw, feature_columns)
    sample_validation = validate_customer_columns(sample, feature_columns)
    assert raw_validation.is_valid, raw_validation
    assert sample_validation.is_valid, sample_validation

    features = prepare_customer_features(raw, feature_columns)
    assert list(features.columns) == feature_columns
    assert not features.isna().any().any()

    scored_sample = score_customers(model, sample, feature_columns)
    assert {"ChurnProbability", "Prediction", "ChurnRiskLevel"}.issubset(
        scored_sample.columns
    )
    assert scored_sample["ChurnProbability"].between(0, 1).all()

    _, x_test, _, y_test = train_test_split(
        features,
        raw["Exited"],
        test_size=0.20,
        random_state=42,
    )
    probabilities = model.predict_proba(x_test)[:, 1]
    metrics = evaluate_predictions(y_test, probabilities)
    assert metrics["roc_auc"] > 0.80

    scored_raw = score_customers(model, raw, feature_columns)
    risk_df = add_credit_risk(scored_raw)
    assert "CreditRiskScore" in risk_df.columns

    impact = calculate_business_impact(
        scored_raw,
        annual_customer_value=750,
        retention_cost=85,
        expected_save_rate=0.18,
    )
    assert impact["revenue_at_risk"] >= 0

    print("Smoke test passed")
    print(f"Rows checked: {len(raw):,}")
    print(f"ROC-AUC: {metrics['roc_auc']:.3f}")
    print(f"Sample predictions: {len(scored_sample):,}")


if __name__ == "__main__":
    main()