import pandas as pd
import streamlit as st

from src.model_utils import clean_data, load_dataset, load_metrics, load_model

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📉",
    layout="wide",
)

st.title("📉 Customer Churn Prediction")
st.caption("Telecom customer churn analysis and machine learning prediction")

try:
    df = clean_data(load_dataset())
except Exception as exc:
    st.error("Could not load the dataset. Check your internet connection and try again.")
    st.exception(exc)
    st.stop()

model = load_model()
metrics = load_metrics()

# Sidebar
st.sidebar.header("Project Navigation")
page = st.sidebar.radio(
    "Go to",
    ["Overview", "Model Performance", "Predict Churn"],
)

if page == "Overview":
    st.subheader("Dataset Overview")

    c1, c2, c3 = st.columns(3)
    c1.metric("Customers", f"{len(df):,}")
    c2.metric("Features", f"{df.shape[1] - 1}")
    c3.metric("Churn Rate", f"{(df['Churn'].eq('Yes').mean() * 100):.1f}%")

    st.dataframe(df.head(20), use_container_width=True)

    st.subheader("Churn Distribution")
    distribution = (
        df["Churn"]
        .value_counts()
        .rename_axis("Churn")
        .reset_index(name="Customers")
    )
    st.bar_chart(distribution.set_index("Churn"))

    st.subheader("Business Interpretation")
    st.write(
        "The objective is to identify customers who are likely to leave the "
        "telecom service. Predictions can be used as an input for customer "
        "retention strategies."
    )

elif page == "Model Performance":
    st.subheader("Model Performance")

    if not metrics:
        st.warning("No trained model found. Run `python train.py` first.")
        st.stop()

    best_model = metrics.get("best_model", "Not available")
    st.success(f"Selected model: {best_model}")

    rows = []
    for name, values in metrics.items():
        if isinstance(values, dict) and "accuracy" in values:
            rows.append(
                {
                    "Model": name,
                    "Accuracy": values["accuracy"],
                    "Precision": values["precision"],
                    "Recall": values["recall"],
                    "F1 Score": values["f1_score"],
                    "ROC-AUC": values["roc_auc"],
                }
            )

    st.dataframe(
        pd.DataFrame(rows).set_index("Model"),
        use_container_width=True,
    )

    st.subheader("Confusion Matrix")
    try:
        st.image("reports/confusion_matrix.png")
    except Exception:
        st.info("Run `python train.py` to generate the confusion matrix.")

elif page == "Predict Churn":
    st.subheader("Predict Customer Churn")

    if model is None:
        st.warning("Model not found. Run `python train.py` first.")
        st.stop()

    col1, col2, col3 = st.columns(3)

    with col1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior Citizen", ["0", "1"])
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.slider("Tenure (months)", 0, 72, 12)
        phone_service = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = st.selectbox(
            "Multiple Lines", ["No phone service", "No", "Yes"]
        )

    with col2:
        internet = st.selectbox(
            "Internet Service", ["DSL", "Fiber optic", "No"]
        )
        online_security = st.selectbox(
            "Online Security", ["No internet service", "No", "Yes"]
        )
        online_backup = st.selectbox(
            "Online Backup", ["No internet service", "No", "Yes"]
        )
        device_protection = st.selectbox(
            "Device Protection", ["No internet service", "No", "Yes"]
        )
        tech_support = st.selectbox(
            "Tech Support", ["No internet service", "No", "Yes"]
        )
        streaming_tv = st.selectbox(
            "Streaming TV", ["No internet service", "No", "Yes"]
        )
        streaming_movies = st.selectbox(
            "Streaming Movies", ["No internet service", "No", "Yes"]
        )

    with col3:
        contract = st.selectbox(
            "Contract", ["Month-to-month", "One year", "Two year"]
        )
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
        monthly = st.number_input(
            "Monthly Charges", min_value=0.0, max_value=200.0, value=70.0
        )
        total = st.number_input(
            "Total Charges", min_value=0.0, max_value=10000.0, value=840.0
        )

    if st.button("🔍 Predict Churn", type="primary"):
        customer = pd.DataFrame(
            [
                {
                    "gender": gender,
                    "SeniorCitizen": senior,
                    "Partner": partner,
                    "Dependents": dependents,
                    "tenure": tenure,
                    "PhoneService": phone_service,
                    "MultipleLines": multiple_lines,
                    "InternetService": internet,
                    "OnlineSecurity": online_security,
                    "OnlineBackup": online_backup,
                    "DeviceProtection": device_protection,
                    "TechSupport": tech_support,
                    "StreamingTV": streaming_tv,
                    "StreamingMovies": streaming_movies,
                    "Contract": contract,
                    "PaperlessBilling": paperless,
                    "PaymentMethod": payment,
                    "MonthlyCharges": monthly,
                    "TotalCharges": total,
                }
            ]
        )

        prediction = model.predict(customer)[0]
        probability = model.predict_proba(customer)[0][
            list(model.classes_).index("Yes")
        ]

        if prediction == "Yes":
            st.error(f"⚠️ Likely to churn — probability: {probability:.1%}")
            st.write(
                "This customer may be considered for a retention-oriented "
                "follow-up."
            )
        else:
            st.success(f"✅ Likely to stay — churn probability: {probability:.1%}")
