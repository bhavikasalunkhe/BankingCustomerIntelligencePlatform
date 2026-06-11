from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.customer_intelligence import (  # noqa: E402
    DEFAULT_FEATURE_COLUMNS,
    evaluate_predictions,
    prepare_customer_features,
)


def train_models(data_path: Path, output_dir: Path, strategy: str) -> pd.DataFrame:
    customers = pd.read_csv(data_path)
    features = prepare_customer_features(customers, DEFAULT_FEATURE_COLUMNS)
    target = customers["Exited"]

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.20,
        random_state=42,
        stratify=target,
    )

    is_balanced = strategy == "balanced"
    class_weight = "balanced" if is_balanced else None
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    xgb_params = {
        "n_estimators": 100,
        "max_depth": 3,
        "learning_rate": 0.10,
        "random_state": 42,
        "eval_metric": "logloss",
    }
    if is_balanced:
        xgb_params["scale_pos_weight"] = scale_pos_weight

    models = {
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight=class_weight),
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=250,
            random_state=42,
            class_weight=class_weight,
            n_jobs=-1,
        ),
        "xgboost": XGBClassifier(**xgb_params),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, model in models.items():
        model.fit(x_train, y_train)
        probabilities = model.predict_proba(x_test)[:, 1]
        metrics = evaluate_predictions(y_test, probabilities)
        rows.append({"model": name, **metrics})
        joblib.dump(model, output_dir / f"{name}.pkl")

    metrics_frame = pd.DataFrame(rows)
    metrics_frame.drop(columns=["confusion_matrix"]).to_csv(
        output_dir / "model_metrics.csv",
        index=False,
    )

    with (output_dir / "model_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2)

    joblib.dump(models["xgboost"], output_dir / "xgb_churn_model.pkl")
    return metrics_frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train churn prediction models.")
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT_DIR / "data" / "raw" / "Churn_Modelling.csv",
        help="Path to the raw churn CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT_DIR / "models",
        help="Directory where trained models and metrics are saved.",
    )
    parser.add_argument(
        "--strategy",
        choices=["baseline", "balanced"],
        default="baseline",
        help="Use baseline for accuracy-style training or balanced for higher churn recall.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    metrics = train_models(args.data, args.output_dir, args.strategy)
    print(metrics.drop(columns=["confusion_matrix"]).to_string(index=False))
