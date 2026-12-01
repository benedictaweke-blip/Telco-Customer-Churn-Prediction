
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

# PROFESSIONAL STYLING

st.markdown("""
<style>
.block-container {
    max-width: 1450px;
    padding-top: 2rem;
}
.hero {
    background: linear-gradient(120deg, #142D4E, #14858D);
    padding: 30px;
    border-radius: 14px;
    color: white;
    margin-bottom: 24px;
}
.hero h1 {
    color: white;
    font-size: 32px;
    margin: 0;
}
.hero p {
    color: #E2E8F0;
    margin-bottom: 0;
}
.stButton > button,
.stFormSubmitButton > button {
    background-color: #14858D;
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
}
.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background-color: #106B72;
    color: white;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
    <p>TELCO INTELLIGENCE | CUSTOMER ANALYTICS</p>
    <h1>Customer Retention Intelligence</h1>
    <p>Predict risk. Prioritise customers. Improve retention.</p>
</div>
""", unsafe_allow_html=True)

# KEY PERFORMANCE INDICATORS

k1, k2, k3, k4 = st.columns(4)

k1.metric("Dataset Records", "7,043")
k2.metric("Historical Churn", "26.54%")
k3.metric("Historical Churned Customers", "1,869")
k4.metric("Model Features", len(metadata["features"]))

st.divider()

# DEMO CUSTOMER PROFILES

high_risk = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 3,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 95.0,
    "TotalCharges": 285.0
}

low_risk = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "Yes",
    "tenure": 60,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "Yes",
    "OnlineBackup": "Yes",
    "DeviceProtection": "Yes",
    "TechSupport": "Yes",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Two year",
    "PaperlessBilling": "No",
    "PaymentMethod": "Bank transfer (automatic)",
    "MonthlyCharges": 65.0,
    "TotalCharges": 3900.0
}

def load_profile(profile):
    for feature in metadata["features"]:
        if feature in profile:
            st.session_state[feature] = profile[feature]

    st.session_state.pop("prediction", None)

# READABLE FIELD LABELS

labels = {
    "gender": "Gender",
    "SeniorCitizen": "Senior Citizen",
    "Partner": "Has a Partner",
    "Dependents": "Has Dependents",
    "tenure": "Customer Tenure (Months)",
    "PhoneService": "Phone Service",
    "MultipleLines": "Multiple Phone Lines",
    "InternetService": "Internet Service",
    "OnlineSecurity": "Online Security",
    "OnlineBackup": "Online Backup",
    "DeviceProtection": "Device Protection",
    "TechSupport": "Technical Support",
    "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming Movies",
    "Contract": "Contract Type",
    "PaperlessBilling": "Paperless Billing",
    "PaymentMethod": "Payment Method",
    "MonthlyCharges": "Monthly Charges",
    "TotalCharges": "Total Charges"
}

def customer_input(feature):
    settings = config[feature]
    label = labels.get(feature, feature)

    if feature == "SeniorCitizen":
        return st.selectbox(
            label,
            [0, 1],
            format_func=lambda x: "Yes" if x else "No",
            key=feature
        )

    if settings["type"] == "categorical":
        return st.selectbox(
            label,
            settings["options"],
            key=feature
        )

    if feature == "tenure":
        return st.number_input(
            label,
            min_value=int(settings["min"]),
            max_value=int(settings["max"]),
            value=int(settings["default"]),
            step=1,
            key=feature
        )

    return st.number_input(
        label,
        min_value=float(settings["min"]),
        max_value=float(settings["max"]),
        value=float(settings["default"]),
        step=0.01,
        key=feature
    )

# INPUT VALIDATION

def validate_customer(customer):
    errors = []

    phone = customer.get("PhoneService")
    lines = customer.get("MultipleLines")

    if phone == "No" and lines != "No phone service":
        errors.append(
            "Select 'No phone service' for Multiple Phone Lines."
        )

    if phone == "Yes" and lines == "No phone service":
        errors.append(
            "Multiple Phone Lines must be Yes or No."
        )

    internet_features = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies"
    ]

    for feature in internet_features:
        value = customer.get(feature)

        if customer.get("InternetService") == "No":
            if value != "No internet service":
                errors.append(
                    f"{labels[feature]} must be "
                    "'No internet service'."
                )
        elif value == "No internet service":
            errors.append(
                f"{labels[feature]} must be Yes or No."
            )

    if customer.get("tenure") == 0:
        if customer.get("TotalCharges", 0) > 0:
            errors.append(
                "A customer with zero tenure should "
                "have zero total charges."
            )

    return errors

# RETENTION RECOMMENDATIONS

def retention_actions(customer, score):
    actions = []

    if score >= 0.50:
        actions.append(
            "Initiate proactive customer outreach."
        )

        if customer.get("Contract") == "Month-to-month":
            actions.append(
                "Explore longer-term contract incentives."
            )

        if customer.get("tenure", 0) <= 12:
            actions.append(
                "Strengthen early customer engagement."
            )

        if customer.get("InternetService") == "Fiber optic":
            actions.append(
                "Review service quality and satisfaction."
            )

        if customer.get("MonthlyCharges", 0) >= 60:
            actions.append(
                "Review pricing and available packages."
            )

        if customer.get("TechSupport") == "No":
            actions.append(
                "Explore additional technical support."
            )

    else:
        actions.append(
            "Maintain customer engagement and "
            "monitor satisfaction."
        )

    return actions

# APPLICATION NAVIGATION

individual_tab, batch_tab, insights_tab = st.tabs([
    "Individual Prediction",
    "Batch Prediction",
    "Model Insights"
])
with individual_tab:

    left, right = st.columns([1.2, 1])

    with left:

        st.subheader("Customer Profile")

        st.caption(
            "Enter customer information or load "
            "a sample profile to explore the model."
        )

        b1, b2 = st.columns(2)

        b1.button(
            "Load High-Risk Profile",
            on_click=load_profile,
            args=(high_risk,),
            use_container_width=True
        )

        b2.button(
            "Load Low-Risk Profile",
            on_click=load_profile,
            args=(low_risk,),
            use_container_width=True
        )

        customer = {}

        with st.form("customer_form"):

            groups = {
                "Customer Demographics": [
                    "gender", "SeniorCitizen",
                    "Partner", "Dependents", "tenure"
                ],
                "Services and Subscriptions": [
                    "PhoneService", "MultipleLines",
                    "InternetService", "OnlineSecurity",
                    "OnlineBackup", "DeviceProtection",
                    "TechSupport", "StreamingTV",
                    "StreamingMovies"
                ],
                "Contract and Billing": [
                    "Contract", "PaperlessBilling",
                    "PaymentMethod", "MonthlyCharges",
                    "TotalCharges"
                ]
            }

            for group, features in groups.items():

                with st.expander(group, expanded=True):

                    columns = st.columns(2)

                    for i, feature in enumerate(features):

                        with columns[i % 2]:
                            customer[feature] = customer_input(
                                feature
                            )

            submitted = st.form_submit_button(
                "Analyse Customer",
                use_container_width=True
            )

        if submitted:

            errors = validate_customer(customer)

            if errors:

                st.session_state.pop("prediction", None)

                for error in errors:
                    st.error(error)

            else:

                customer_df = pd.DataFrame(
                    [customer],
                    columns=metadata["features"]
                )

                positive_index = list(model.classes_).index(1)

                score = float(
                    model.predict_proba(customer_df)[
                        0, positive_index
                    ]
                )

                st.session_state["prediction"] = {
                    "score": score,
                    "customer": customer.copy()
                }

    with right:

        st.subheader("Customer Risk Assessment")

        result = st.session_state.get("prediction")

        if result:

            score = result["score"]
            analysed_customer = result["customer"]

            if score >= 0.70:
                risk = "HIGH RISK"
                colour = "#E76F51"

            elif score >= 0.50:
                risk = "MODERATE RISK"
                colour = "#D4A017"

            else:
                risk = "LOW RISK"
                colour = "#14858D"

            st.markdown(f"""
            <div style="
                text-align:center;
                padding:25px;
                border:2px solid {colour};
                border-radius:14px;
                margin-bottom:20px;
            ">
                <p>CHURN RISK SCORE</p>
                <h1 style="
                    color:{colour};
                    font-size:64px;
                    margin:0;
                ">{score:.1%}</h1>
                <h3 style="color:{colour};">
                    {risk}
                </h3>
                <div style="
                    background:#DDE3EA;
                    border-radius:10px;
                    height:14px;
                    overflow:hidden;
                ">
                    <div style="
                        width:{score * 100}%;
                        background:{colour};
                        height:14px;
                    "></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.caption(
                "Results reflect the last submitted profile."
            )

            st.subheader("Recommended Retention Actions")

            for action in retention_actions(
                analysed_customer, score
            ):
                st.write("• " + action)

        else:

            st.info(
                "Load a demo profile or enter customer "
                "information, then click Analyse Customer."
            )

        st.divider()

        st.subheader("Decision Support")

        st.write(
            "This application helps retention teams "
            "identify customers for further review "
            "and prioritise engagement."
        )

        st.caption(
            "Risk scores are not calibrated probabilities. "
            "Risk thresholds are illustrative. "
            "Recommendations are rule-based, not causal."
        )

# BATCH CUSTOMER PREDICTION

with batch_tab:

    st.header("Bulk Customer Risk Analysis")

    st.write(
        "Upload a customer dataset to identify "
        "at-risk customers and prioritise retention."
    )

    st.info(
        "Use fictional or anonymised customer data only."
    )

    features = metadata["features"]

    # Downloadable sample dataset

    sample_data = pd.DataFrame([
        {"customerID": "DEMO-001", **high_risk},
        {"customerID": "DEMO-002", **low_risk}
    ])

    st.download_button(
        "Download Sample Customer CSV",
        data=sample_data.to_csv(index=False),
        file_name="sample_customers.csv",
        mime="text/csv"
    )

    uploaded_file = st.file_uploader(
        "Upload Customer Dataset",
        type=["csv"],
        key="batch_upload"
    )

    if uploaded_file is not None:

        try:

            batch_data = pd.read_csv(
                uploaded_file,
                dtype={"customerID": str}
            )

            st.subheader("Dataset Preview")

            st.dataframe(
                batch_data.head(10),
                use_container_width=True
            )

            st.write(
                f"Customer records uploaded: "
                f"{len(batch_data):,}"
            )

            missing_columns = [
                feature for feature in features
                if feature not in batch_data.columns
            ]

            if missing_columns:

                st.error(
                    "Missing required columns: "
                    + ", ".join(missing_columns)
                )

            elif batch_data.empty:

                st.error("The uploaded dataset is empty.")

            elif len(batch_data) > 50000:

                st.error(
                    "Please upload a maximum of "
                    "50,000 customer records."
                )

            else:

                if st.button(
                    "Analyse All Customers",
                    key="run_batch",
                    use_container_width=True
                ):

                    with st.spinner(
                        "Analysing customer churn risk..."
                    ):

                        clean_data = batch_data[
                            features
                        ].copy()

                        invalid = pd.Series(
                            False,
                            index=clean_data.index
                        )

                        for feature in features:

                            settings = config[feature]

                            if feature == "SeniorCitizen":

                                clean_data[feature] = (
                                    pd.to_numeric(
                                        clean_data[feature],
                                        errors="coerce"
                                    )
                                )

                                invalid |= (
                                    ~clean_data[feature]
                                    .isin([0, 1])
                                )

                            elif settings["type"] == "categorical":

                                clean_data[feature] = (
                                    clean_data[feature]
                                    .astype("string")
                                    .str.strip()
                                )

                                invalid |= (
                                    ~clean_data[feature]
                                    .isin(settings["options"])
                                )

                            else:

                                clean_data[feature] = (
                                    pd.to_numeric(
                                        clean_data[feature],
                                        errors="coerce"
                                    )
                                )

                                invalid |= (
                                    clean_data[feature].isna()
                                    | (
                                        clean_data[feature]
                                        < settings["min"]
                                    )
                                    | (
                                        clean_data[feature]
                                        > settings["max"]
                                    )
                                )

                                if feature == "tenure":
                                    invalid |= (
                                        clean_data[feature] % 1
                                        != 0
                                    )

                        invalid |= clean_data.isna().any(
                            axis=1
                        )

                        valid_data = clean_data.loc[
                            ~invalid
                        ].copy()

                        for index, row in valid_data.iterrows():

                            if validate_customer(
                                row.to_dict()
                            ):
                                invalid.loc[index] = True

                        valid_data = clean_data.loc[
                            ~invalid
                        ].copy()

                        if invalid.any():

                            st.warning(
                                f"{int(invalid.sum()):,} "
                                "invalid records were excluded."
                            )

                            st.dataframe(
                                batch_data.loc[invalid],
                                use_container_width=True
                            )

                        if valid_data.empty:

                            st.error(
                                "No valid customer records "
                                "are available for prediction."
                            )

                        else:

                            valid_data["SeniorCitizen"] = (
                                valid_data["SeniorCitizen"]
                                .astype(int)
                            )

                            valid_data["tenure"] = (
                                valid_data["tenure"]
                                .astype(int)
                            )

                            positive_index = list(
                                model.classes_
                            ).index(1)

                            scores = model.predict_proba(
                                valid_data[features]
                            )[:, positive_index]

                            results = batch_data.loc[
                                valid_data.index
                            ].copy()

                            results["Churn_Risk_Score"] = (
                                scores * 100
                            )

                            results["Risk_Category"] = [
                                "High" if score >= 0.70
                                else "Moderate" if score >= 0.50
                                else "Low"
                                for score in scores
                            ]

                            results["Retention_Recommendations"] = [
                                "; ".join(
                                    retention_actions(
                                        row.to_dict(),
                                        score
                                    )
                                )
                                for (_, row), score in zip(
                                    valid_data.iterrows(),
                                    scores
                                )
                            ]

                            results = results.sort_values(
                                "Churn_Risk_Score",
                                ascending=False
                            )

                            results["Churn_Risk_Score"] = (
                                results["Churn_Risk_Score"]
                                .round(2)
                            )

                            st.session_state["batch_results"] = (
                                results
                            )

                            st.session_state["batch_source"] = (
                                uploaded_file.getvalue()
                            )

                results = st.session_state.get(
                    "batch_results"
                )

                same_file = (
                    st.session_state.get("batch_source")
                    == uploaded_file.getvalue()
                )

                if results is not None and same_file:

                    st.success(
                        "Customer risk analysis completed."
                    )

                    high_count = int(
                        (results["Risk_Category"] == "High").sum()
                    )

                    moderate_count = int(
                        (results["Risk_Category"] == "Moderate").sum()
                    )

                    low_count = int(
                        (results["Risk_Category"] == "Low").sum()
                    )

                    c1, c2, c3, c4 = st.columns(4)

                    c1.metric(
                        "Customers Analysed",
                        f"{len(results):,}"
                    )

                    c2.metric("High Risk", high_count)
                    c3.metric("Moderate Risk", moderate_count)
                    c4.metric("Low Risk", low_count)

                    st.subheader(
                        "Customer Risk Distribution"
                    )

                    distribution = pd.DataFrame({
                        "Risk Category": [
                            "High", "Moderate", "Low"
                        ],
                        "Customers": [
                            high_count,
                            moderate_count,
                            low_count
                        ]
                    }).set_index("Risk Category")

                    st.bar_chart(
                        distribution,
                        color="#14858D"
                    )

                    st.subheader(
                        "Prioritised Customer Retention List"
                    )

                    selected_risk = st.selectbox(
                        "Filter by Risk Category",
                        ["All", "High", "Moderate", "Low"]
                    )

                    if selected_risk == "All":

                        filtered = results

                    else:

                        filtered = results[
                            results["Risk_Category"]
                            == selected_risk
                        ]

                    display_columns = [
                        "customerID",
                        "Churn_Risk_Score",
                        "Risk_Category",
                        "Contract",
                        "MonthlyCharges",
                        "Retention_Recommendations"
                    ]

                    display_columns = [
                        column for column in display_columns
                        if column in filtered.columns
                    ]

                    st.dataframe(
                        filtered[display_columns],
                        use_container_width=True,
                        hide_index=True
                    )

                    st.download_button(
                        "Download Full Retention Report",
                        data=results.to_csv(index=False),
                        file_name="customer_retention_report.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

                    st.caption(
                        "Scores are not calibrated probabilities. "
                        "Risk thresholds are illustrative and "
                        "recommendations are rule-based."
                    )

        except Exception as error:

            st.error(
                "Unable to process the uploaded dataset. "
                "Check the CSV format and customer values."
            )

            st.caption(
                f"Error type: {type(error).__name__}"
            )



with insights_tab:

    st.header("Model Overview")

    st.write(
        "The application uses a class-weighted "
        "Logistic Regression model trained on "
        "the IBM Telco Customer Churn dataset."
    )

    m1, m2, m3 = st.columns(3)

    m1.metric("Training Records", "5,634")
    m2.metric("Test Records", "1,409")
    m3.metric("Train/Test Split", "80/20")

    st.subheader("Model Selection")

    st.write(
        "Logistic Regression, Random Forest and "
        "Balanced Logistic Regression were compared "
        "during model development."
    )

    st.write(
        "Balanced Logistic Regression was selected "
        "to prioritise the identification of "
        "potentially churning customers."
    )

    st.subheader("Historical Churn by Contract")

    contract_data = pd.DataFrame({
        "Contract": [
            "Month-to-month",
            "One year",
            "Two year"
        ],
        "Churn rate (%)": [
            42.71, 11.27, 2.83
        ]
    }).set_index("Contract")

    st.bar_chart(
        contract_data,
        color="#14858D"
    )

    st.subheader("Model Limitations")

    st.write(
        "• Trained on a historical telecom dataset.\n\n"
        "• Performance may differ on new customer populations.\n\n"
        "• Class-weighted scores are not calibrated probabilities.\n\n"
        "• Retention actions require business validation.\n\n"
        "• Demographic features require fairness review "
        "before real-world use."
    )

st.divider()

st.caption(
    "Telco Customer Intelligence V2 | "
    "Python • Scikit-learn • Streamlit • Predictive Analytics"
)
