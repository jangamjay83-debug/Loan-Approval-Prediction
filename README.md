# 🏦 Loan Approval Prediction App

A machine learning-powered web application that predicts loan approval chances in real-time. Built with **Streamlit** and **scikit-learn**, the app takes applicant details as input and instantly delivers a prediction with a confidence score.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikit-learn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📌 Project Overview

Dream Housing Finance deals in home loans across urban, semi-urban, and rural areas. This app automates the loan eligibility process by predicting whether a loan application will be **approved** or **rejected** based on applicant details such as income, credit history, education, and more.

The model was trained on historical loan data using exploratory data analysis, feature engineering, and classification algorithms.

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| **🔮 Real-time Prediction** | Instantly predicts loan approval status (Approved / Rejected) |
| **📊 Confidence Score** | Displays prediction probability with a visual progress bar |
| **📋 Sidebar Input Form** | Clean sidebar layout for entering all applicant details |
| **📈 Key Metrics Dashboard** | Shows computed Total Income, EMI, and Balance Income at a glance |
| **📜 Prediction History** | Tracks all predictions made in the current session in a table |
| **✅ Input Validation** | Warns users about invalid inputs before making a prediction |
| **⚡ Cached Model Loading** | Model is loaded once and cached for fast subsequent predictions |
| **🎉 Visual Feedback** | Balloons animation for approvals, snowfall animation for rejections |

---

## 🛠️ Tech Stack

- **Frontend:** Streamlit
- **Backend/ML:** Python, scikit-learn, NumPy, Pandas
- **Model Serialization:** Joblib
- **Data Analysis:** Jupyter Notebook (for EDA & model training)

---

## 📂 Project Structure

```
LoanProject/
├── app.py                  # Streamlit web application
├── loan_model.pkl          # Trained ML model (serialized)
├── loanprediction.ipynb    # Jupyter Notebook (EDA, feature engineering, model training)
├── trainloan.csv           # Training dataset
├── testloan.csv            # Test dataset
├── submission.csv          # Model predictions on test data
└── README.md               # Project documentation
```

---

## 🔧 Feature Engineering

The following derived features are computed from raw applicant inputs to improve model accuracy:

| Feature | Formula |
|---------|---------|
| `Total_Income` | `ApplicantIncome + CoapplicantIncome` |
| `Total_Income_log` | `log(Total_Income)` |
| `LoanAmount_log` | `log(LoanAmount)` |
| `EMI` | `LoanAmount / Loan_Amount_Term` |
| `Balance Income` | `Total_Income - EMI` |

---

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or above
- pip (Python package manager)

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/TejasSonawane02/LoanProject.git
   cd LoanProject
   ```

2. **Install dependencies:**
   ```bash
   pip install streamlit pandas numpy scikit-learn joblib
   ```

3. **Run the application:**
   ```bash
   streamlit run app.py
   ```

4. Open your browser at `http://localhost:8501`

---

## 📸 How It Works

1. Enter applicant details (gender, income, loan amount, credit history, etc.) in the **sidebar**
2. View computed metrics (Total Income, EMI, Balance Income) on the main page
3. Click **"Predict Loan Status"** to get the result
4. See the **approval/rejection** along with a **confidence percentage**
5. Switch to the **History tab** to review all predictions made in the session

---

## 📊 Model Training Summary

- **Algorithm:** Classification model trained in `loanprediction.ipynb`
- **Dataset:** 614 training samples with 13 features
- **Target Variable:** `Loan_Status` (Y = Approved, N = Rejected)
- **Key Insight:** ~69% of loan applications in the dataset were approved
- **Preprocessing:** Missing value imputation, log transformation, one-hot encoding

---

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Open an issue for bugs or feature requests
- Submit a pull request with improvements

---

## 👨‍💻 Developed By

**Tejas Sonawane**

