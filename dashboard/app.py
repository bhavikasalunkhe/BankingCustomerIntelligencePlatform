from __future__ import annotations

import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

CACHE_DIR = ROOT_DIR / ".cache" / "matplotlib"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR))

from src.customer_intelligence import (  # noqa: E402
    add_credit_risk,
    calculate_business_impact,
    evaluate_predictions,
    get_feature_columns,
    prepare_customer_features,
    recommend_product,
    recommend_retention_actions,
    score_customers,
    validate_customer_columns,
)


DATA_PATH = ROOT_DIR / "data" / "raw" / "Churn_Modelling.csv"
SEGMENT_PATH = ROOT_DIR / "data" / "processed" / "customer_segments.csv"
MODEL_PATH = ROOT_DIR / "models" / "xgb_churn_model.pkl"

SEGMENT_LABELS = {
    0: "Premium Customers",
    1: "Basic Customers",
    2: "Young Investors",
    3: "Senior Customers",
}

SEGMENT_ACTIONS = {
    "Premium Customers": "Priority banking and investment offers",
    "Basic Customers": "Low-friction cross-sell bundles",
    "Young Investors": "Digital savings and starter investment products",
    "Senior Customers": "Retirement planning and advisory support",
}


st.set_page_config(
    page_title="Banking Customer Intelligence Platform",
    page_icon="🏦",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def load_customer_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_data(show_spinner=False)
def load_segment_data() -> pd.DataFrame:
    segments = pd.read_csv(SEGMENT_PATH)
    segments["SegmentName"] = segments["Cluster"].map(SEGMENT_LABELS)
    return segments


@st.cache_data(show_spinner=False)
def get_scored_customers(
    _model,
    customers: pd.DataFrame,
    feature_columns: tuple[str, ...],
) -> pd.DataFrame:
    return score_customers(_model, customers, feature_columns)


@st.cache_data(show_spinner=False)
def get_holdout_predictions(
    _model,
    customers: pd.DataFrame,
    feature_columns: tuple[str, ...],
) -> tuple[pd.DataFrame, pd.Series, np.ndarray]:
    features = prepare_customer_features(customers, feature_columns)
    target = customers["Exited"]
    _, x_test, _, y_test = train_test_split(
        features,
        target,
        test_size=0.20,
        random_state=42,
    )
    probabilities = _model.predict_proba(x_test)[:, 1]
    return x_test, y_test, probabilities


@st.cache_data(show_spinner=False)
def build_model_comparison(
    _xgb_model,
    customers: pd.DataFrame,
    feature_columns: tuple[str, ...],
) -> pd.DataFrame:
    features = prepare_customer_features(customers, feature_columns)
    target = customers["Exited"]
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.20,
        random_state=42,
    )

    models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000),
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            random_state=42,
            n_jobs=-1,
        ),
    }

    rows = []
    for name, model in models.items():
        model.fit(x_train, y_train)
        probabilities = model.predict_proba(x_test)[:, 1]
        rows.append({"Model": name, **evaluate_predictions(y_test, probabilities)})

    xgb_probabilities = _xgb_model.predict_proba(x_test)[:, 1]
    rows.append({"Model": "XGBoost", **evaluate_predictions(y_test, xgb_probabilities)})
    return pd.DataFrame(rows).drop(columns=["confusion_matrix"])


@st.cache_data(show_spinner=False)
def build_shap_summary(_model, feature_sample: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    try:
        import shap

        explainer = shap.TreeExplainer(_model)
        values = explainer.shap_values(feature_sample)
        if isinstance(values, list):
            values = values[1] if len(values) > 1 else values[0]
        values = np.asarray(values)
        if values.ndim == 3:
            values = values[:, :, 1 if values.shape[2] > 1 else 0]
        importance = np.abs(values).mean(axis=0)
        source = "SHAP"
    except Exception:
        importance = getattr(_model, "feature_importances_", np.zeros(feature_sample.shape[1]))
        source = "Model importance fallback"

    summary = pd.DataFrame(
        {"Feature": feature_sample.columns, "Importance": importance}
    ).sort_values("Importance", ascending=False)
    return summary, source


def percent(value: float) -> str:
    return f"{value:.1%}"


def currency(value: float) -> str:
    return f"£{value:,.0f}"


def metric_row(items: list[tuple[str, str]]) -> None:
    columns = st.columns(len(items))
    for column, (label, value) in zip(columns, items):
        column.metric(label, value)


def add_style() -> None:
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.5rem; }
        div[data-testid="stMetric"] {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            padding: 14px 16px;
        }
        .insight-box {
            background: #f8fafc;
            border: 1px solid #dbe4ee;
            border-left: 4px solid #0f766e;
            border-radius: 8px;
            padding: 16px 18px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def sidebar(customers: pd.DataFrame, metrics: dict[str, object]) -> str:
    st.sidebar.markdown(
        "<h2 style='text-align:center;'>Banking Customer<br>Intelligence Platform</h2>",
        unsafe_allow_html=True,
    )
    selected = st.sidebar.radio(
        "Navigation",
        [
            "🏠 Home",
            "📉 Churn",
            "🤖 Models",
            "🔍 SHAP",
            "👥 Segmentation",
            "🛡️ Credit Risk",
            "🎁 Recommendations",
            "📂 Bulk Prediction",
        ],
    )
    st.sidebar.metric("Customers", f"{len(customers):,}")
    st.sidebar.metric("Churn Rate", percent(customers["Exited"].mean()))
    st.sidebar.metric("Model ROC-AUC", f"{metrics['roc_auc']:.3f}")
    st.sidebar.markdown("---")
    st.sidebar.success(
        "Designed by Miss Bhavika Salunkhe\n\nMSc Data Science, University of Bristol"
    )
    return selected


def churn_gauge(probability: float) -> go.Figure:
    return go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            number={"suffix": "%", "valueformat": ".1f"},
            title={"text": "Churn Probability"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#0f766e"},
                "steps": [
                    {"range": [0, 30], "color": "#dcfce7"},
                    {"range": [30, 70], "color": "#fef3c7"},
                    {"range": [70, 100], "color": "#fee2e2"},
                ],
            },
        )
    )


def render_home(customers: pd.DataFrame, scored: pd.DataFrame, metrics: dict[str, object]) -> None:
    st.subheader("Executive Dashboard")

    high_risk_count = int((scored["ChurnProbability"] >= 0.70).sum())
    metric_row(
        [
            ("Customers", f"{len(customers):,}"),
            ("Observed Churn Rate", percent(customers["Exited"].mean())),
            ("High Churn Risk", f"{high_risk_count:,}"),
            ("XGBoost ROC-AUC", f"{metrics['roc_auc']:.3f}"),
        ]
    )

    left, right = st.columns(2)
    with left:
        churn_data = customers.assign(
            ChurnStatus=np.where(customers["Exited"] == 1, "Exited", "Retained")
        )
        fig = px.pie(
            churn_data,
            names="ChurnStatus",
            hole=0.45,
            title="Retained vs Exited Customers",
        )
        st.plotly_chart(fig, use_container_width=True)
    with right:
        geography = (
            customers.groupby("Geography", as_index=False)
            .agg(ChurnRate=("Exited", "mean"), Customers=("CustomerId", "count"))
            .sort_values("ChurnRate", ascending=False)
        )
        fig = px.bar(
            geography,
            x="Geography",
            y="ChurnRate",
            text=geography["ChurnRate"].map(lambda value: f"{value:.1%}"),
            title="Churn Rate by Geography",
        )
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Business Impact")
    c1, c2, c3 = st.columns(3)
    annual_value = c1.number_input("Annual customer value", 100, 5000, 750, 50)
    retention_cost = c2.number_input("Retention cost", 10, 1000, 85, 5)
    save_rate = c3.slider("Expected save rate", 0, 60, 18, 1) / 100
    impact = calculate_business_impact(scored, annual_value, retention_cost, save_rate)
    metric_row(
        [
            ("Revenue at Risk", currency(impact["revenue_at_risk"])),
            ("Campaign Cost", currency(impact["campaign_cost"])),
            ("Expected Saved Value", currency(impact["expected_saved_value"])),
            ("Net Opportunity", currency(impact["net_opportunity"])),
        ]
    )

    st.markdown("### Risk Queue")
    columns = [
        "CustomerId",
        "Surname",
        "Geography",
        "Age",
        "Balance",
        "NumOfProducts",
        "IsActiveMember",
        "ChurnProbability",
        "ChurnRiskLevel",
    ]
    st.dataframe(
        scored.sort_values("ChurnProbability", ascending=False)[columns].head(15),
        use_container_width=True,
        hide_index=True,
    )


def render_churn(model, feature_columns: tuple[str, ...]) -> None:
    st.header("📉 Customer Churn Prediction")

    with st.form("single_prediction"):
        left, right = st.columns(2)
        with left:
            credit_score = st.slider("Credit Score", 300, 900, 650)
            age = st.slider("Age", 18, 90, 35)
            tenure = st.slider("Tenure", 0, 10, 5)
            balance = st.number_input("Balance", min_value=0.0, value=50000.0)
            salary = st.number_input("Estimated Salary", min_value=0.0, value=50000.0)
        with right:
            products = st.selectbox("Number of Products", [1, 2, 3, 4])
            has_card = st.selectbox("Has Credit Card", [0, 1], index=1)
            active = st.selectbox("Active Member", [0, 1], index=1)
            geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
            gender = st.selectbox("Gender", ["Female", "Male"])

        submitted = st.form_submit_button("Predict Churn")

    if not submitted:
        return

    input_row = pd.DataFrame(
        [
            {
                "CreditScore": credit_score,
                "Age": age,
                "Tenure": tenure,
                "Balance": balance,
                "NumOfProducts": products,
                "HasCrCard": has_card,
                "IsActiveMember": active,
                "EstimatedSalary": salary,
                "Geography_Germany": int(geography == "Germany"),
                "Geography_Spain": int(geography == "Spain"),
                "Gender_Male": int(gender == "Male"),
            }
        ]
    )
    scored = score_customers(model, input_row, feature_columns)
    probability = float(scored.loc[0, "ChurnProbability"])

    left, right = st.columns(2)
    with left:
        st.plotly_chart(churn_gauge(probability), use_container_width=True)
    with right:
        st.subheader("Prediction Result")
        st.metric("Risk Band", scored.loc[0, "ChurnRiskLevel"])
        st.metric("Model Prediction", "Likely to Churn" if scored.loc[0, "Prediction"] else "Likely to Stay")
        st.metric("Probability", percent(probability))
        st.markdown("#### Recommended Actions")
        for action in recommend_retention_actions(probability, scored.iloc[0]):
            st.write(f"- {action}")


def render_models(
    model,
    customers: pd.DataFrame,
    feature_columns: tuple[str, ...],
    y_test: pd.Series,
    probabilities: np.ndarray,
) -> None:
    st.header("🤖 Machine Learning Model Comparison")
    comparison = build_model_comparison(model, customers, feature_columns)
    st.dataframe(
        comparison[["Model", "accuracy", "precision", "recall", "f1", "roc_auc"]].style.format(
            {
                "accuracy": "{:.3f}",
                "precision": "{:.3f}",
                "recall": "{:.3f}",
                "f1": "{:.3f}",
                "roc_auc": "{:.3f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    best = comparison.sort_values("roc_auc", ascending=False).iloc[0]
    st.success(f"Best model by ROC-AUC: {best['Model']} ({best['roc_auc']:.3f})")

    left, right = st.columns(2)
    with left:
        metric_data = comparison.melt(
            id_vars="Model",
            value_vars=["accuracy", "precision", "recall", "f1", "roc_auc"],
            var_name="Metric",
            value_name="Score",
        )
        fig = px.bar(metric_data, x="Model", y="Score", color="Metric", barmode="group")
        fig.update_yaxes(range=[0, 1])
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fpr, tpr, _ = roc_curve(y_test, probabilities)
        fig = px.area(x=fpr, y=tpr, labels={"x": "False Positive Rate", "y": "True Positive Rate"})
        fig.add_shape(type="line", line={"dash": "dash"}, x0=0, x1=1, y0=0, y1=1)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Threshold Tuning")
    threshold = st.slider("Decision threshold", 0.10, 0.90, 0.50, 0.05)
    threshold_metrics = evaluate_predictions(y_test, probabilities, threshold)
    metric_row(
        [
            ("Accuracy", f"{threshold_metrics['accuracy']:.3f}"),
            ("Precision", f"{threshold_metrics['precision']:.3f}"),
            ("Recall", f"{threshold_metrics['recall']:.3f}"),
            ("F1 Score", f"{threshold_metrics['f1']:.3f}"),
        ]
    )

    matrix = threshold_metrics["confusion_matrix"]
    fig = px.imshow(
        matrix,
        text_auto=True,
        color_continuous_scale="Blues",
        labels={"x": "Predicted", "y": "Actual", "color": "Customers"},
        x=["Stay", "Churn"],
        y=["Stay", "Churn"],
    )
    st.plotly_chart(fig, use_container_width=True)


def render_shap(model, customers: pd.DataFrame, feature_columns: tuple[str, ...]) -> None:
    st.header("🔍 Explainable AI")
    features = prepare_customer_features(customers, feature_columns)
    sample_size = st.slider("Sample size", 100, min(1500, len(features)), min(600, len(features)), 100)
    sample = features.sample(sample_size, random_state=42)
    summary, source = build_shap_summary(model, sample)
    st.caption(f"Source: {source}")

    fig = px.bar(
        summary.head(12).sort_values("Importance"),
        x="Importance",
        y="Feature",
        orientation="h",
        title="Global Feature Importance",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Individual Explanation")
    index = st.number_input("Customer row", 0, len(customers) - 1, 0, 1)
    customer = customers.iloc[[int(index)]]
    scored = score_customers(model, customer, feature_columns)
    feature_row = prepare_customer_features(customer, feature_columns)
    importance, local_source = build_shap_summary(model, feature_row)

    metric_row(
        [
            ("Customer ID", str(customer.iloc[0]["CustomerId"])),
            ("Churn Probability", percent(float(scored.iloc[0]["ChurnProbability"]))),
            ("Risk Band", str(scored.iloc[0]["ChurnRiskLevel"])),
        ]
    )
    st.caption(f"Source: {local_source}")
    st.dataframe(
        importance.head(10),
        use_container_width=True,
        hide_index=True,
    )


def render_segmentation() -> None:
    st.header("👥 Customer Segmentation")
    segments = load_segment_data()
    summary = (
        segments.groupby("SegmentName", as_index=False)
        .agg(
            Customers=("CustomerId", "count"),
            AverageAge=("Age", "mean"),
            AverageBalance=("Balance", "mean"),
            AverageProducts=("NumOfProducts", "mean"),
            ChurnRate=("Exited", "mean"),
        )
        .assign(Action=lambda frame: frame["SegmentName"].map(SEGMENT_ACTIONS))
        .sort_values("Customers", ascending=False)
    )

    left, right = st.columns(2)
    with left:
        fig = px.pie(summary, names="SegmentName", values="Customers", hole=0.4)
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = px.scatter(
            segments,
            x="Age",
            y="Balance",
            color="SegmentName",
            size="EstimatedSalary",
            hover_data=["CustomerId", "CreditScore"],
        )
        st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        summary.style.format(
            {
                "AverageAge": "{:.1f}",
                "AverageBalance": "£{:,.0f}",
                "AverageProducts": "{:.2f}",
                "ChurnRate": "{:.1%}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )


def render_credit_risk(scored: pd.DataFrame) -> None:
    st.header("🛡️ Credit Risk Assessment")
    risk_df = add_credit_risk(scored)
    metric_row(
        [
            ("High Credit Risk", f"{(risk_df['CreditRiskLevel'] == 'High Risk').sum():,}"),
            ("Medium Credit Risk", f"{(risk_df['CreditRiskLevel'] == 'Medium Risk').sum():,}"),
            ("Low Credit Risk", f"{(risk_df['CreditRiskLevel'] == 'Low Risk').sum():,}"),
            ("Average Risk Score", f"{risk_df['CreditRiskScore'].mean():.1f}"),
        ]
    )

    left, right = st.columns(2)
    with left:
        counts = risk_df["CreditRiskLevel"].value_counts().reset_index()
        counts.columns = ["Risk Level", "Customers"]
        fig = px.pie(counts, names="Risk Level", values="Customers", hole=0.4)
        st.plotly_chart(fig, use_container_width=True)
    with right:
        drivers = pd.DataFrame(
            {
                "Driver": [
                    "Low credit score",
                    "High balance exposure",
                    "Churn probability",
                    "Inactive membership",
                    "Product stress",
                ],
                "Weight": [0.45, 0.20, 0.20, 0.10, 0.05],
            }
        )
        fig = px.bar(drivers, x="Weight", y="Driver", orientation="h", text="Weight")
        st.plotly_chart(fig, use_container_width=True)

    columns = [
        "CustomerId",
        "Surname",
        "CreditScore",
        "Balance",
        "IsActiveMember",
        "ChurnProbability",
        "CreditRiskScore",
        "CreditRiskLevel",
    ]
    st.markdown("### Highest Priority Customers")
    st.dataframe(
        risk_df.sort_values("CreditRiskScore", ascending=False)[columns].head(20),
        use_container_width=True,
        hide_index=True,
    )


def render_recommendations() -> None:
    st.header("🎁 Product Recommendation Engine")
    with st.form("recommendation_form"):
        left, right = st.columns(2)
        with left:
            age = st.slider("Customer Age", 18, 90, 35)
            balance = st.number_input("Account Balance", min_value=0.0, value=50000.0)
            products = st.selectbox("Number of Products", [1, 2, 3, 4])
        with right:
            active = st.selectbox("Active Member", [0, 1], index=1)
            churn_probability = st.slider("Churn Probability", 0, 100, 25) / 100
            segment = st.selectbox("Segment", list(SEGMENT_ACTIONS.keys()))
        submitted = st.form_submit_button("Generate Recommendation")

    if submitted:
        recommendation = recommend_product(
            {
                "Age": age,
                "Balance": balance,
                "NumOfProducts": products,
                "IsActiveMember": active,
                "ChurnProbability": churn_probability,
                "Segment": segment,
            }
        )
        st.success(f"Recommended Product: {recommendation['offer']}")
        st.markdown(
            f"""
            <div class="insight-box">
                <strong>Reason</strong><br>
                {recommendation['reason']}
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_bulk_prediction(model, feature_columns: tuple[str, ...]) -> None:
    st.header("📂 Bulk Customer Churn Prediction")
    uploaded_file = st.file_uploader("Upload Customer CSV", type=["csv"])
    if uploaded_file is None:
        st.info("Use raw customer columns or the encoded columns from sample_customers.csv.")
        return

    uploaded = pd.read_csv(uploaded_file)
    st.dataframe(uploaded.head(), use_container_width=True)

    validation = validate_customer_columns(uploaded, feature_columns)
    if not validation.is_valid:
        st.error(f"Upload cannot be scored. Missing columns: {', '.join(validation.missing_columns)}")
        return

    st.success(f"Detected {validation.schema_type} customer schema.")
    if not st.button("Run Bulk Prediction"):
        return

    try:
        scored_upload = score_customers(model, uploaded, feature_columns)
    except ValueError as exc:
        st.error(str(exc))
        return

    metric_row(
        [
            ("Rows Scored", f"{len(scored_upload):,}"),
            ("High Risk Customers", f"{(scored_upload['ChurnRiskLevel'] == 'High Risk').sum():,}"),
            ("Average Churn Probability", percent(scored_upload["ChurnProbability"].mean())),
        ]
    )
    st.dataframe(scored_upload.head(30), use_container_width=True, hide_index=True)
    st.download_button(
        "Download Results",
        data=scored_upload.to_csv(index=False),
        file_name="customer_predictions.csv",
        mime="text/csv",
    )


def main() -> None:
    add_style()
    model = load_model()
    feature_columns = tuple(get_feature_columns(model))
    customers = load_customer_data()
    scored = get_scored_customers(model, customers, feature_columns)
    _, y_test, probabilities = get_holdout_predictions(model, customers, feature_columns)
    holdout_metrics = evaluate_predictions(y_test, probabilities)

    st.title("🏦 Banking Customer Intelligence Platform")
    selected = sidebar(customers, holdout_metrics)

    if selected == "🏠 Home":
        render_home(customers, scored, holdout_metrics)
    elif selected == "📉 Churn":
        render_churn(model, feature_columns)
    elif selected == "🤖 Models":
        render_models(model, customers, feature_columns, y_test, probabilities)
    elif selected == "🔍 SHAP":
        render_shap(model, customers, feature_columns)
    elif selected == "👥 Segmentation":
        render_segmentation()
    elif selected == "🛡️ Credit Risk":
        render_credit_risk(scored)
    elif selected == "🎁 Recommendations":
        render_recommendations()
    elif selected == "📂 Bulk Prediction":
        render_bulk_prediction(model, feature_columns)

    st.markdown("---")
    st.caption("Built using Python, Streamlit, XGBoost, SHAP and machine learning.")


if __name__ == "__main__":
    main()
