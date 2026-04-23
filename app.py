# ---------------- IMPORTS ----------------
import streamlit as st
import pandas as pd
import numpy as np
import pickle

# ---------------- LOAD FILES ----------------
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
columns = pickle.load(open("columns.pkl", "rb"))

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Customer Segmentation", layout="centered")

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #1f1f2e, #2c2c54);
    color: white;
}
.title {
    text-align: center;
    font-size: 34px;
    font-weight: bold;
}
.subtitle {
    text-align: center;
    color: #cccccc;
    margin-bottom: 20px;
}
.result {
    text-align: center;
    font-size: 24px;
    font-weight: bold;
    color: #00ffcc;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.markdown('<div class="title">💡 Customer Segmentation AI</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Predict customer type using ML</div>', unsafe_allow_html=True)

# ---------------- INPUTS ----------------
col1, col2 = st.columns(2)

with col1:
    income = st.number_input("💰 Income", min_value=0)
    age = st.number_input("🎂 Age", min_value=0)

with col2:
    web = st.number_input("🛒 Web Purchases", min_value=0)
    store = st.number_input("🏬 Store Purchases", min_value=0)

deals = st.number_input("🏷️ Deals Purchases", min_value=0)

education = st.selectbox("🎓 Education", ["Graduation", "Master", "PhD"])
marital = st.selectbox("💍 Marital Status", ["Single", "Married"])

# ---------------- PREDICTION ----------------
if st.button("🚀 Predict Customer Type"):

    try:
        # STEP 1: Create full dataframe with same columns
        input_df = pd.DataFrame(np.zeros((1, len(columns))), columns=columns)

        # STEP 2: Fill numeric features
        if 'Income' in input_df.columns:
            input_df['Income'] = income
        if 'Age' in input_df.columns:
            input_df['Age'] = age
        if 'NumWebPurchases' in input_df.columns:
            input_df['NumWebPurchases'] = web
        if 'NumStorePurchases' in input_df.columns:
            input_df['NumStorePurchases'] = store
        if 'NumDealsPurchases' in input_df.columns:
            input_df['NumDealsPurchases'] = deals

        # STEP 3: One-hot encoding
        edu_col = f"Education_{education}"
        mar_col = f"Marital_Status_{marital}"

        if edu_col in input_df.columns:
            input_df[edu_col] = 1
        if mar_col in input_df.columns:
            input_df[mar_col] = 1

        # STEP 4: Ensure numeric type
        input_df = input_df.astype(float)

        # 🔥 STEP 5: CONVERT TO NUMPY (KEY FIX)
        input_array = input_df.values

        # STEP 6: Scale (now no column mismatch error)
        input_scaled = scaler.transform(input_array)

        # STEP 7: Predict
        prediction = model.predict(input_scaled)[0]

        st.success(f"🎯 Customer Type: {prediction}")
        st.balloons()

    except Exception as e:
        st.error(f"❌ Error: {str(e)}")