import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ---------- PAGE CONFIG ----------
st.set_page_config(page_title="Loan Approval Predictor", page_icon="🏦", layout="centered")

# ---------- LOAD MODEL (CACHED) ----------
@st.cache_resource
def load_model():
    return joblib.load("loan_model.pkl")

model = load_model()

# ---------- CUSTOM STYLES ----------
st.markdown("""
    <style>
    .main {
        background: linear-gradient(to right, #e3f2fd, #ffffff);
        font-family: "Segoe UI", sans-serif;
    }
    .stButton>button {
        background-color: #1565c0;
        color: white;
        border-radius: 10px;
        height: 50px;
        width: 100%;
        font-size: 18px;
    }
    .stButton>button:hover {
        background-color: #0d47a1;
    }
    .css-1d391kg, .stTextInput, .stSelectbox {
        border-radius: 10px;
    }
    </style>
""", unsafe_allow_html=True)

# ---------- TITLE SECTION ----------
st.markdown("<h1 style='text-align:center; color:#0d47a1;'>🏦 Loan Approval Prediction App</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;'>Enter applicant details in the sidebar and predict loan approval chances instantly.</p>", unsafe_allow_html=True)

# ---------- INITIALIZE SESSION STATE ----------
if "history" not in st.session_state:
    st.session_state.history = []

# ---------- SIDEBAR INPUTS ----------
st.sidebar.header("📋 Applicant Details")

Gender = st.sidebar.selectbox("👤 Gender", ["Male", "Female"])
Married = st.sidebar.selectbox("💍 Married", ["Yes", "No"])
Dependents = st.sidebar.selectbox("👶 Dependents", ["0", "1", "2", "3+"])
Education = st.sidebar.selectbox("🎓 Education", ["Graduate", "Not Graduate"])
Self_Employed = st.sidebar.selectbox("💼 Self Employed", ["Yes", "No"])
Property_Area = st.sidebar.selectbox("🏘 Property Area", ["Urban", "Semiurban", "Rural"])

st.sidebar.markdown("---")

ApplicantIncome = st.sidebar.number_input("💰 Applicant Income", min_value=0, value=5000, step=500)
CoapplicantIncome = st.sidebar.number_input("🤝 Coapplicant Income", min_value=0, value=0, step=500)
LoanAmount = st.sidebar.number_input("🏦 Loan Amount (in thousands)", min_value=1, value=150, step=10)
Loan_Amount_Term = st.sidebar.number_input("📅 Loan Term (months)", min_value=1, value=360, step=12)
Credit_History = st.sidebar.selectbox("⭐ Credit History (1 = good, 0 = bad)", [1.0, 0.0])

# ---------- FEATURE ENGINEERING ----------
Total_Income = ApplicantIncome + CoapplicantIncome
Total_Income_log = 0 if Total_Income <= 0 else np.log(Total_Income)
LoanAmount_log = 0 if LoanAmount <= 0 else np.log(LoanAmount)
EMI = 0 if Loan_Amount_Term == 0 else LoanAmount / Loan_Amount_Term
Balance_Income = Total_Income - EMI

# ---------- CREATE INPUT DF ----------
input_df = pd.DataFrame({
    'Gender': [Gender],
    'Married': [Married],
    'Dependents': [Dependents],
    'Education': [Education],
    'Self_Employed': [Self_Employed],
    'ApplicantIncome': [ApplicantIncome],
    'CoapplicantIncome': [CoapplicantIncome],
    'LoanAmount': [LoanAmount],
    'Loan_Amount_Term': [Loan_Amount_Term],
    'Credit_History': [Credit_History],
    'Property_Area': [Property_Area],
    'LoanAmount_log': [LoanAmount_log],
    'Total_Income': [Total_Income],
    'Total_Income_log': [Total_Income_log],
    'EMI': [EMI],
    'Balance Income': [Balance_Income]
})

# ---------- ENCODING ----------
input_encoded = pd.get_dummies(input_df)
model_features = model.feature_names_in_
input_encoded = input_encoded.reindex(columns=model_features, fill_value=0)

# ---------- TABS ----------
tab_predict, tab_history = st.tabs(["🔮 Predict", "📜 History"])

with tab_predict:
    st.markdown("---")

    # Key Metrics
    col_m1, col_m2, col_m3 = st.columns(3)
    col_m1.metric("💵 Total Income", f"₹{Total_Income:,.0f}")
    col_m2.metric("📊 EMI", f"₹{EMI:,.2f}K")
    col_m3.metric("💰 Balance Income", f"₹{Balance_Income:,.2f}")

    st.markdown("---")
    st.markdown("<h3 style='text-align:center;'>🔮 Click below to Predict</h3>", unsafe_allow_html=True)

    # Input Validation
    valid = True
    if ApplicantIncome <= 0 and CoapplicantIncome <= 0:
        st.warning("⚠️ Please enter a valid Applicant or Coapplicant Income.")
        valid = False

    center_btn = st.columns([1, 2, 1])
    with center_btn[1]:
        if st.button("Predict Loan Status", use_container_width=True):
            if not valid:
                st.error("❌ Please fix the input errors above before predicting.")
            else:
                prediction = model.predict(input_encoded)[0]

                # Prediction probability
                proba = None
                if hasattr(model, "predict_proba"):
                    proba = model.predict_proba(input_encoded)[0]

                if prediction == 1:
                    st.success("✅ Loan will likely be **APPROVED!** 🎉")
                    if proba is not None:
                        confidence = proba[1] * 100
                        st.progress(int(confidence))
                        st.info(f"📊 Approval Confidence: **{confidence:.1f}%**")
                    st.balloons()
                else:
                    st.error("❌ Loan will likely be **REJECTED.** 😔")
                    if proba is not None:
                        confidence = proba[0] * 100
                        st.progress(int(confidence))
                        st.info(f"📊 Rejection Confidence: **{confidence:.1f}%**")
                    st.snow()

                # Save to history
                st.session_state.history.append({
                    "Gender": Gender,
                    "Married": Married,
                    "Dependents": Dependents,
                    "Education": Education,
                    "Self Employed": Self_Employed,
                    "Income": ApplicantIncome,
                    "Co-Income": CoapplicantIncome,
                    "Loan Amt": LoanAmount,
                    "Term": Loan_Amount_Term,
                    "Credit": Credit_History,
                    "Area": Property_Area,
                    "Result": "✅ Approved" if prediction == 1 else "❌ Rejected",
                    "Confidence": f"{confidence:.1f}%" if proba is not None else "N/A"
                })

with tab_history:
    st.markdown("### 📜 Prediction History (this session)")
    if st.session_state.history:
        history_df = pd.DataFrame(st.session_state.history)
        st.dataframe(history_df, use_container_width=True)

        if st.button("🗑️ Clear History"):
            st.session_state.history = []
            st.rerun()
    else:
        st.info("No predictions yet. Go to the **Predict** tab and make your first prediction!")

# ---------- FOOTER ----------
st.markdown("<br><hr><p style='text-align:center; color:gray;'>Developed by Tejas Sonawane | Loan Approval Prediction </p>", unsafe_allow_html=True)
