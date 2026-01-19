import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Car Price Prediction", page_icon="🚗")

st.title("🚗 Used Car Price Prediction")
st.write("Fill the details and click **Predict Price**.")

bundle = joblib.load("car_price_bundle.pkl")
model = bundle["model"]
scaler = bundle["scaler"]
encoder = bundle["encoder"]
num_cols = bundle["num_cols"]
cat_cols = bundle["cat_cols"]

# --- Inputs ---
col1, col2 = st.columns(2)

with col1:
    year = st.number_input("Year", 1990, 2026, 2015)
    km_driven = st.number_input("KM Driven", 0, 500000, 50000, step=1000)
    fuel = st.selectbox("Fuel", ["Petrol", "Diesel", "CNG", "LPG", "Electric"])
    transmission = st.selectbox("Transmission", ["Manual", "Automatic"])
with col2:
    seller_type = st.selectbox("Seller Type", ["Individual", "Dealer", "Trustmark Dealer"])
    owner = st.selectbox("Owner", ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner", "Test Drive Car"])
    mileage = st.number_input("Mileage (number)", 0.0, 100.0, 18.0, step=0.1)
    engine = st.number_input("Engine (CC)", 0.0, 10000.0, 1200.0, step=10.0)
    max_power = st.number_input("Max Power (bhp)", 0.0, 1000.0, 80.0, step=1.0)
    seats = st.number_input("Seats", 2, 10, 5)

# Build input row
row = {
    "year": year,
    "km_driven": km_driven,
    "mileage": mileage,
    "engine": engine,
    "max_power": max_power,
    "seats": seats,
    "fuel": fuel,
    "seller_type": seller_type,
    "transmission": transmission,
    "owner": owner
}
X_input = pd.DataFrame([row])

# --- Predict ---
if st.button("🔮 Predict Price"):
    # scale numeric
    X_num_scaled = scaler.transform(X_input[num_cols])
    # encode categorical
    X_cat = encoder.transform(X_input[cat_cols])
    # combine
    X_final = np.hstack([X_num_scaled, X_cat])

    pred_log = model.predict(X_final)[0]

    # Convert from log-transformed value back to actual price
    pred = np.expm1(pred_log)

    st.success(f"✅ Predicted Selling Price: ₹{pred:,.0f}")

