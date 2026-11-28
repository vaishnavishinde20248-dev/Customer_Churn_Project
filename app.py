
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# Project paths
BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "cleaned_customer_data.csv"
MODEL_PATH = BASE_DIR / "models" / "churn_model.pkl"
RESULT_PATH = BASE_DIR / "outputs" / "model_comparison.csv"
MATRIX_PATH = BASE_DIR / "outputs" / "confusion_matrix.png"

# Page configuration
st.set_page_config(
    page_title="ChurnGuard AI",
    page_icon="📊",
    layout="wide"
)

st.title("📊 ChurnGuard AI")
st.subheader("Customer Churn Analysis and Prediction")

# Check required files
if not DATA_PATH.exists() or not MODEL_PATH.exists():
    st.error(
        "Dataset or trained model not found. "
        "Please run train_model.py again."
    )
    st.stop()

# Load dataset and trained model
df = pd.read_csv(DATA_PATH)
model = joblib.load(MODEL_PATH)

# Navigation
page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Churn Analysis",
        "Model Performance",
        "Customer Prediction",
        "Retention Recommendations"
    ]
)

# Dashboard
if page == "Dashboard":

    st.header("Business Overview")

    total = len(df)
    churned = int((df["Churn"] == 1).sum())
    retained = int((df["Churn"] == 0).sum())
    churn_rate = churned / total * 100 if total else 0

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Customers", total)
    c2.metric("Churned Customers", churned)
    c3.metric("Retained Customers", retained)
    c4.metric("Churn Rate", f"{churn_rate:.1f}%")

    st.info(
        f"This dashboard uses a dataset containing {total:,} "
        "customer records for educational purposes."
    )

    st.subheader("Dataset Preview")
    st.dataframe(df.head(20), use_container_width=True)

    st.download_button(
        "Download Dataset",
        df.to_csv(index=False).encode("utf-8"),
        file_name="cleaned_customer_data.csv",
        mime="text/csv"
    )

# Churn Analysis
elif page == "Churn Analysis":

    st.header("Customer Churn Analysis")

    # Graph 1: Churn Distribution
    st.subheader("1. Churn Distribution")

    counts = df["Churn"].map({
        0: "No Churn",
        1: "Churn"
    }).value_counts()

    st.bar_chart(counts)

    # Graph 2: Contract Type vs Churn
    st.subheader("2. Contract Type vs Churn")

    contract_table = pd.crosstab(
        df["Contract"],
        df["Churn"].map({
            0: "No Churn",
            1: "Churn"
        })
    )

    st.bar_chart(contract_table)

    # Graph 3: Tenure vs Churn
    st.subheader("3. Tenure vs Churn")

    tenure_table = df.groupby("Churn")["Tenure"].mean()
    tenure_table.index = ["No Churn", "Churn"]

    st.bar_chart(tenure_table)

    # Graph 4: Monthly Charges vs Churn
    st.subheader("4. Monthly Charges vs Churn")

    charge_table = df.groupby("Churn")["MonthlyCharges"].mean()
    charge_table.index = ["No Churn", "Churn"]

    st.bar_chart(charge_table)

    # Graph 5: Technical Support vs Churn
    st.subheader("5. Technical Support vs Churn")

    support_table = pd.crosstab(
        df["TechSupport"],
        df["Churn"].map({
            0: "No Churn",
            1: "Churn"
        }),
        normalize="index"
    ) * 100

    st.bar_chart(support_table)

    st.caption(
        "These graphs show relationships in the dataset. "
        "They do not independently establish cause and effect."
    )

# Model Performance
elif page == "Model Performance":

    st.header("Machine Learning Model Comparison")

    if RESULT_PATH.exists():

        results = pd.read_csv(RESULT_PATH)

        st.dataframe(results, use_container_width=True)

        st.subheader("Algorithm Metrics")

        st.bar_chart(
            results.set_index("Model")[
                ["Accuracy", "Precision", "Recall", "F1 Score"]
            ]
        )

        st.download_button(
            "Download Model Comparison",
            results.to_csv(index=False).encode("utf-8"),
            file_name="model_comparison.csv",
            mime="text/csv"
        )

    else:
        st.warning(
            "Model comparison results not found. "
            "Please run train_model.py first."
        )

    if MATRIX_PATH.exists():
        st.subheader("Confusion Matrix")
        st.image(str(MATRIX_PATH))

    else:
        st.warning("Confusion matrix image not found.")

# Customer Prediction
elif page == "Customer Prediction":

    st.header("Predict Customer Churn Risk")

    with st.form("customer_form"):

        tenure = st.slider(
            "Tenure (Months)",
            min_value=0,
            max_value=72,
            value=12
        )

        monthly = st.number_input(
            "Monthly Charges",
            min_value=0.0,
            max_value=100000.0,
            value=70.0
        )

        contract = st.selectbox(
            "Contract Type",
            ["Month-to-month", "One year", "Two year"]
        )

        internet = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        support = st.selectbox(
            "Technical Support",
            ["Yes", "No"]
        )

        submitted = st.form_submit_button(
            "Predict Churn Risk"
        )

    if submitted:

        customer = pd.DataFrame([{
            "Tenure": tenure,
            "MonthlyCharges": monthly,
            "Contract": contract,
            "InternetService": internet,
            "TechSupport": support
        }])

        try:
            probability = model.predict_proba(customer)[0][1]
            risk = probability * 100

            st.metric(
                "Estimated Churn Risk",
                f"{risk:.1f}%"
            )

            if risk >= 70:
                st.error("High Risk")
            elif risk >= 40:
                st.warning("Medium Risk")
            else:
                st.success("Low Risk")

            st.caption(
                "This is a model-based estimate. "
                "A customer's future behaviour cannot be predicted "
                "with certainty."
            )

        except Exception as error:
            st.error(
                "Prediction failed. Please check whether the input "
                "columns match the features used during model training."
            )
            st.code(str(error))

# Retention Recommendations
elif page == "Retention Recommendations":

    st.header("Retention Recommendation Center")

    try:
        probabilities = model.predict_proba(
            df.drop(columns=["Churn"])
        )[:, 1]

        report = df.copy()

        report["Churn_Risk_Percent"] = (
            probabilities * 100
        ).round(2)

        report["Risk_Category"] = pd.cut(
            report["Churn_Risk_Percent"],
            bins=[-0.01, 40, 70, 100],
            labels=["Low", "Medium", "High"]
        )

        selected = st.selectbox(
            "Choose Risk Category",
            ["All", "High", "Medium", "Low"]
        )

        if selected != "All":
            report = report[
                report["Risk_Category"] == selected
            ]

        report = report.sort_values(
            "Churn_Risk_Percent",
            ascending=False
        )

        st.dataframe(
            report,
            use_container_width=True
        )

        st.subheader("Suggested Retention Actions")

        st.write(
            "- High risk: Contact the customer and understand their needs."
        )

        st.write(
            "- Month-to-month contract: Explain the benefits "
            "of longer-term plans."
        )

        st.write(
            "- No technical support: Review available support plans."
        )

        st.write(
            "- High monthly charges: Review suitable plans "
            "and available pricing options."
        )

        st.caption(
            "These are general suggestions based on customer "
            "attributes and risk categories. Their effectiveness "
            "has not been independently verified."
        )

        st.download_button(
            "Download Customer Risk Report",
            report.to_csv(index=False).encode("utf-8"),
            file_name="customer_risk_report.csv",
            mime="text/csv"
        )

    except Exception as error:
        st.error(
            "Unable to generate the customer risk report. "
            "Please check the dataset columns and trained model."
        )
        st.code(str(error))

# Sidebar footer
st.sidebar.markdown("---")
st.sidebar.caption("ChurnGuard AI | Data Mining Project")
