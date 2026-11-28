
import streamlit as st
import pandas as pd
import joblib
import json
from pathlib import Path

st.set_page_config(
    page_title="Telco Customer Intelligence",
    page_icon="📊",
    layout="wide"
)

BASE = Path(__file__).resolve().parent

@st.cache_resource
def load_model():
    return joblib.load(
        BASE / "churn_prediction_model.joblib"
    )

model = load_model()

with open(BASE / "input_config.json") as f:
    config = json.load(f)

with open(BASE / "model_config.json") as f:
    metadata = json.load(f)

st.title("📊 Telco Customer Intelligence")
st.subheader("Customer Churn Prediction & Retention")

st.write(
    "Assess customer churn risk using a trained "
    "Balanced Logistic Regression model."
)

st.divider()

left, right = st.columns([1.2, 1])

customer = {}

with left:
    st.header("Customer Profile")

    with st.form("customer_form"):

        for feature in metadata["features"]:

            settings = config[feature]

            if feature == "SeniorCitizen":
                customer[feature] = st.selectbox(
                    "Senior Citizen",
                    [0, 1],
                    format_func=lambda x: "Yes" if x else "No"
                )

            elif settings["type"] == "categorical":
                customer[feature] = st.selectbox(
                    feature,
                    settings["options"]
                )

            elif feature == "tenure":
                customer[feature] = st.number_input(
                    "Tenure (Months)",
                    min_value=int(settings["min"]),
                    max_value=int(settings["max"]),
                    value=int(settings["default"])
                )

            else:
                customer[feature] = st.number_input(
                    feature,
                    min_value=settings["min"],
                    max_value=settings["max"],
                    value=settings["default"],
                    step=0.01
                )

        submitted = st.form_submit_button(
            "Predict Customer Churn",
            use_container_width=True
        )

with right:
    st.header("Prediction Results")

    if submitted:

        customer_df = pd.DataFrame(
            [customer],
            columns=metadata["features"]
        )

        score = float(
            model.predict_proba(customer_df)[0, 1]
        )

        st.metric("Churn Risk Score", f"{score:.1%}")
        st.progress(score)

        if score >= 0.70:
            st.error("HIGH CHURN RISK")

        elif score >= 0.50:
            st.warning("MODERATE CHURN RISK")

        else:
            st.success("LOW CHURN RISK")

        st.subheader("Retention Recommendations")

        if score >= 0.50:

            st.write("• Initiate proactive customer contact.")

            if customer.get("Contract") == "Month-to-month":
                st.write(
                    "• Explore longer-term contract incentives."
                )

            if customer.get("tenure", 0) <= 12:
                st.write(
                    "• Strengthen early customer engagement."
                )

            if customer.get("InternetService") == "Fiber optic":
                st.write(
                    "• Review service quality and satisfaction."
                )

            if customer.get("MonthlyCharges", 0) >= 60:
                st.write(
                    "• Review pricing and available packages."
                )

        else:
            st.write(
                "Maintain customer engagement and "
                "monitor satisfaction."
            )

    else:
        st.info(
            "Complete the customer profile and "
            "click Predict Customer Churn."
        )

    st.divider()

    st.subheader("About the Model")

    st.write("Algorithm: Balanced Logistic Regression")
    st.write("Dataset: IBM Telco Customer Churn")
    st.write("Total customer records: 7,043")
    st.write("Historical churn rate: 26.54%")

    st.caption(
        "The risk score is not a calibrated probability. "
        "Risk categories are illustrative thresholds. "
        "Retention recommendations are rule-based and "
        "do not establish causal relationships."
    )

st.divider()

st.caption(
    "Customer Churn Prediction | Python | "
    "Scikit-learn | Streamlit | Data Analytics Portfolio"
)
