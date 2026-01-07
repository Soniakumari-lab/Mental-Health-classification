import streamlit as st
import pandas as pd
import joblib

# Load trained Random Forest model
model = joblib.load("mental_health_rf_model.pkl")

st.set_page_config(layout="wide")
st.title("Mental Health Treatment Prediction (Tech Industry)")

st.markdown("""
**Educational & analytical tool only.  
Not a medical diagnostic system.**
""")

st.header("Employee Profile")

# 1. User Input
age = st.slider("Age", 18, 70, 30)
family_history = st.selectbox("Family History of Mental Illness", ["Yes", "No"])
work_interfere = st.selectbox(
    "Mental Health Interferes With Work",
    ["Never", "Rarely", "Sometimes", "Often"]
)
benefits = st.selectbox(
    "Employer Provides Mental Health Benefits",
    ["Yes", "No", "Don't know"]
)
remote_work = st.selectbox("Remote Work", ["Yes", "No"])
company_size = st.selectbox(
    "Company Size",
    ["1-5", "6-25", "26-100", "100-500", "500-1000", "More than 1000"]
)

# 2. Prepare Input for Prediction
input_df = pd.DataFrame({
    "Age": [age],
    "family_history": [family_history],
    "work_interfere": [work_interfere],
    "benefits": [benefits],
    "remote_work": [remote_work],
    "company_size": [company_size]
})

# 3. Prediction
if st.button("Predict Treatment Probability"):
    probability = model.predict_proba(input_df)[0][1]
    prediction = model.predict(input_df)[0]

    st.subheader("Prediction Result")
    st.metric(
        "Probability of Seeking Treatment",
        f"{probability * 100:.2f}%"
    )

    if prediction == 1:
        st.success("Model Prediction: Likely to Seek Treatment")
    else:
        st.info("Model Prediction: Unlikely to Seek Treatment")
