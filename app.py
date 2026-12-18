import streamlit as st
import pandas as pd
import joblib
import os

# ============================
# Load Model and Artifacts
# ============================
@st.cache_resource
def load_artifacts():
    rf_model = joblib.load("model_artifacts/rf_model.pkl")
    scaler = joblib.load("model_artifacts/scaler.pkl")
    le_month = joblib.load("model_artifacts/le_month.pkl")
    le_visitor = joblib.load("model_artifacts/le_visitor.pkl")
    feature_columns = joblib.load("model_artifacts/feature_columns.pkl")
    return rf_model, scaler, le_month, le_visitor, feature_columns

rf_model, scaler, le_month, le_visitor, feature_columns = load_artifacts()

st.set_page_config(page_title="D2C Purchase Intent Predictor", page_icon="🛒")
st.title("🛒 D2C Purchase Intent Predictor")
st.write("Enter the customer's browsing session details, and the model will predict whether they will purchase or not.")

# ============================
# Form
# ============================
with st.form("purchase_form"):
    st.subheader("Browsing Behavior")
    col1, col2 = st.columns(2)

    with col1:
        administrative = st.number_input("Administrative (Pages)", min_value=0, value=0)
        administrative_duration = st.number_input("Administrative Duration (Seconds)", min_value=0.0, value=0.0)
        informational = st.number_input("Informational (Pages)", min_value=0, value=0)
        informational_duration = st.number_input("Informational Duration (Seconds)", min_value=0.0, value=0.0)
        product_related = st.number_input("Product Related (Pages)", min_value=0, value=1)
        product_related_duration = st.number_input("Product Related Duration (Seconds)", min_value=0.0, value=0.0)
        bounce_rates = st.number_input("Bounce Rate", min_value=0.0, max_value=1.0, value=0.02, format="%.4f")

    with col2:
        exit_rates = st.number_input("Exit Rate", min_value=0.0, max_value=1.0, value=0.02, format="%.4f")
        page_values = st.number_input("Page Values", min_value=0.0, value=0.0)
        special_day = st.slider("Special Day (Closeness to Special Occasion)", 0.0, 1.0, 0.0, step=0.1)
        month = st.selectbox("Month", list(le_month.classes_))
        operating_systems = st.number_input("Operating Systems (Code)", min_value=1, value=1)
        browser = st.number_input("Browser (Code)", min_value=1, value=1)
        region = st.number_input("Region (Code)", min_value=1, value=1)

    st.subheader("Additional Information")
    col3, col4 = st.columns(2)
    with col3:
        traffic_type = st.number_input("Traffic Type (Code)", min_value=1, value=1)
        visitor_type = st.selectbox("Visitor Type", list(le_visitor.classes_))
    with col4:
        weekend = st.checkbox("Is Weekend Visit?")

    submitted = st.form_submit_button("Predict Result 🔍")

# ============================
# Prediction Logic
# ============================
if submitted:
    input_dict = {
        "Administrative": administrative,
        "Administrative_Duration": administrative_duration,
        "Informational": informational,
        "Informational_Duration": informational_duration,
        "ProductRelated": product_related,
        "ProductRelated_Duration": product_related_duration,
        "BounceRates": bounce_rates,
        "ExitRates": exit_rates,
        "PageValues": page_values,
        "SpecialDay": special_day,
        "Month": month,
        "OperatingSystems": operating_systems,
        "Browser": browser,
        "Region": region,
        "TrafficType": traffic_type,
        "VisitorType": visitor_type,
        "Weekend": int(weekend),
    }

    row = pd.DataFrame([input_dict])

    # Apply the same encoding used during training
    row["Month"] = le_month.transform(row["Month"].astype(str))
    row["VisitorType"] = le_visitor.transform(row["VisitorType"].astype(str))
    row["Weekend"] = row["Weekend"].astype(int)

    # Reorder columns to match the training feature set
    row = row[feature_columns]

    # Apply Scaling
    row_scaled = scaler.transform(row)

    prediction = rf_model.predict(row_scaled)[0]
    probability = rf_model.predict_proba(row_scaled)[0][1]

    st.divider()
    if prediction == 1:
        st.success("✅ The customer is predicted to **Purchase**")
    else:
        st.error("❌ The customer is predicted to **Not Purchase**")

    st.metric("Purchase Probability", f"{probability:.1%}")
    st.progress(float(probability))

# ============================
# Exit Button Section
# ============================
st.divider()
if st.button("🚪 Exit Application"):
    st.warning("Session ended. You can safely close this tab.")
    os._exit(0)