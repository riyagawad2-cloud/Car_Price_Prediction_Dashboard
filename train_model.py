import streamlit as st
import pandas as pd
import joblib

# Load Model
model = joblib.load("car_price_model.pkl")

# Title
st.title("Car Price Prediction Dashboard")

# User Inputs
year = st.number_input("Year", min_value=2000, max_value=2025, value=2018)

present_price = st.number_input(
    "Present Price",
    min_value=0.0,
    value=5.0
)

kms_driven = st.number_input(
    "Kms Driven",
    min_value=0,
    value=30000
)

fuel_type = st.selectbox(
    "Fuel Type",
    ["Petrol", "Diesel", "CNG"]
)

seller_type = st.selectbox(
    "Seller Type",
    ["Dealer", "Individual"]
)

transmission = st.selectbox(
    "Transmission",
    ["Manual", "Automatic"]
)

owner = st.number_input(
    "Owner",
    min_value=0,
    max_value=5,
    value=0
)

# Encoding
fuel_map = {
    "CNG": 0,
    "Diesel": 1,
    "Petrol": 2
}

seller_map = {
    "Dealer": 0,
    "Individual": 1
}

trans_map = {
    "Automatic": 0,
    "Manual": 1
}

# Predict Button
if st.button("Predict Price"):

    input_data = pd.DataFrame(
        [[
            year,
            present_price,
            kms_driven,
            fuel_map[fuel_type],
            seller_map[seller_type],
            trans_map[transmission],
            owner
        ]],
        columns=[
            "Year",
            "Present_Price",
            "Kms_Driven",
            "Fuel_Type",
            "Seller_Type",
            "Transmission",
            "Owner"
        ]
    )

    prediction = model.predict(input_data)

    # Predicted Price
    st.success(
        f"Predicted Selling Price: ₹ {prediction[0]:.2f} Lakhs"
    )

    # Input Details Table
    st.subheader("Input Details")
    st.dataframe(input_data)

    # Bar Chart
    st.subheader("Predicted Price Chart")

    chart_data = pd.DataFrame({
        "Category": ["Predicted Price"],
        "Price": [prediction[0]]
    })

    st.bar_chart(
        chart_data.set_index("Category")
    )