import streamlit as st
import pickle
import numpy as np

# load model and scaler
model = pickle.load(open("model.pkl","rb"))
scaler = pickle.load(open("scaler.pkl","rb"))

st.title("🏦 Bank Prediction App")

st.write("Enter customer details")

# input fields (example — adjust based on your dataset columns)
age = st.number_input("Age", 18, 100)
balance = st.number_input("Balance")
duration = st.number_input("Duration")
campaign = st.number_input("Campaign")

# prediction button
if st.button("Predict"):
    
    input_data = np.array([[age, balance, duration, campaign]])
    
    scaled_data = scaler.transform(input_data)
    
    prediction = model.predict(scaled_data)

    if prediction[0] == 1:
        st.success("Customer will subscribe ✅")
    else:
        st.error("Customer will not subscribe ❌")

