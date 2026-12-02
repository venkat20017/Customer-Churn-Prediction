
import streamlit as st
import requests

# Page configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

API_URL = "http://127.0.0.1:8000/predict"

# Application title
st.title("📊 Customer Churn Prediction")
st.write("Predict whether a customer is likely to leave the company.")

st.divider()

# Customer information form
with st.form("customer_form"):

    st.subheader("Customer Information")

    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior = st.selectbox("Senior Citizen", [0, 1])
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.number_input(
            "Tenure (Months)", min_value=0, max_value=100, value=12
        )
        phone = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = st.selectbox(
            "Multiple Lines", ["No", "Yes", "No phone service"]
        )
        internet = st.selectbox(
            "Internet Service", ["DSL", "Fiber optic", "No"]
        )

    with col2:
        online_security = st.selectbox(
            "Online Security", ["Yes", "No", "No internet service"]
        )
        online_backup = st.selectbox(
            "Online Backup", ["Yes", "No", "No internet service"]
        )
        device_protection = st.selectbox(
            "Device Protection", ["Yes", "No", "No internet service"]
        )
        tech_support = st.selectbox(
            "Tech Support", ["Yes", "No", "No internet service"]
        )
        streaming_tv = st.selectbox(
            "Streaming TV", ["Yes", "No", "No internet service"]
        )
        streaming_movies = st.selectbox(
            "Streaming Movies", ["Yes", "No", "No internet service"]
        )
        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])

    payment = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

    col3, col4 = st.columns(2)

    with col3:
        monthly_charges = st.number_input(
            "Monthly Charges", min_value=0.0, value=75.5
        )

    with col4:
        total_charges = st.number_input(
            "Total Charges", min_value=0.0, value=906.0
        )

    submitted = st.form_submit_button(
        "Predict Churn",
        use_container_width=True
    )

# Prediction
if submitted:

    customer_data = {
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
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
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }

    try:
        with st.spinner("Predicting customer churn..."):

            response = requests.post(
                API_URL,
                json=customer_data,
                timeout=30
            )
            st.write("Submitted customer data:", customer_data)
            st.write("API response:", response.json())

            response.raise_for_status()
            result = response.json()

        st.divider()
        st.subheader("Prediction Result")

        if result["prediction"] == "Yes":
            st.error("⚠️ Customer is likely to churn")
        else:
            st.success("✅ Customer is unlikely to churn")

        probability = result["churn_probability"]

        st.metric(
            "Churn Probability",
            f"{probability * 100:.2f}%"
        )

        st.progress(probability)

        st.info(result["message"])

    except requests.exceptions.ConnectionError:
        st.error(
            "Cannot connect to FastAPI. "
            "Please make sure the backend is running."
        )

    except requests.exceptions.RequestException as e:
        st.error(f"API Error: {e}")

    except Exception as e:
        st.error(f"Unexpected Error: {e}")
