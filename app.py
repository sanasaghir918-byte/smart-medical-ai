import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.datasets import load_breast_cancer
import datetime

# ==========================================
# PAGE CONFIGURATION & CUSTOM HTML/CSS
# ==========================================
st.set_page_config(page_title="Smart Clinical AI System", page_icon="🏥", layout="wide")

st.markdown("""
<style>
    .stApp {
        background-color: #f0f4f8;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    .main-header {
        background: linear-gradient(135deg, #0f2027 0%, #203a43 50%, #2c5364 100%);
        padding: 28px;
        border-radius: 16px;
        color: white;
        text-align: center;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.15);
        margin-bottom: 25px;
    }
    .main-header h1 {
        margin: 0;
        font-size: 30px;
        font-weight: 700;
        color: #ffffff;
    }
    .main-header p {
        margin: 8px 0 0 0;
        font-size: 15px;
        color: #cfd8dc;
    }
    .metric-card {
        background-color: #ffffff;
        padding: 18px;
        border-radius: 12px;
        border-top: 4px solid #2c5364;
        box-shadow: 0 3px 10px rgba(0,0,0,0.06);
        margin-bottom: 20px;
    }
    .danger-box {
        background-color: #ffebee;
        border-left: 6px solid #d32f2f;
        color: #b71c1c;
        padding: 20px;
        border-radius: 10px;
        margin-top: 15px;
    }
    .safe-box {
        background-color: #e8f5e9;
        border-left: 6px solid #388e3c;
        color: #1b5e20;
        padding: 20px;
        border-radius: 10px;
        margin-top: 15px;
    }
    .warn-box {
        background-color: #fff8e1;
        border-left: 6px solid #ffa000;
        color: #e65100;
        padding: 20px;
        border-radius: 10px;
        margin-top: 15px;
    }
    div.stButton > button {
        background: linear-gradient(90deg, #203a43 0%, #2c5364 100%);
        color: white;
        font-size: 16px;
        font-weight: bold;
        border-radius: 10px;
        padding: 12px;
        width: 100%;
        border: none;
    }
    div.stButton > button:hover {
        background: linear-gradient(90deg, #2c5364 0%, #203a43 100%);
    }
</style>
""", unsafe_allow_html=True)

# Initialize Session State for Patient History Log
if "history" not in st.session_state:
    st.session_state.history = []

# Custom HTML Header
st.markdown("""
<div class="main-header">
    <h1>Smart Clinical AI & Multi-Disease Diagnostic System</h1>
    <p>Clinical Lab Analysis, Symptom Screening, BMI Calculator & Automated Medical Reports</p>
</div>
""", unsafe_allow_html=True)

# ==========================================
# SIDEBAR: PATIENT INFO, NAVIGATION & BMI TOOL
# ==========================================
st.sidebar.header("Patient & Navigation")
patient_name = st.sidebar.text_input("Patient Full Name:", "Ayesha Khan")
patient_gender = st.sidebar.selectbox("Gender:", ["Female", "Male"])

selected_disease = st.sidebar.selectbox(
    "Select Diagnostic Module:",
    [
        "Diabetes Prediction (Lab Report)",
        "Heart Disease Prediction (Lab Report)",
        "Breast Cancer Prediction (Biopsy)",
        "Symptom Checker (No Lab Report Needed)"
    ]
)

# Built-in Quick BMI Calculator in Sidebar
st.sidebar.markdown("---")
st.sidebar.subheader("Quick BMI Calculator")
weight_kg = st.sidebar.number_input("Weight (kg):", 20.0, 200.0, 60.0)
height_cm = st.sidebar.number_input("Height (cm):", 100.0, 220.0, 162.0)
calc_bmi = round(weight_kg / ((height_cm / 100) ** 2), 1)
st.sidebar.info(f"Calculated BMI: **{calc_bmi}** (Normal: 18.5 - 24.9)")

# ==========================================
# AI MODEL TRAINING WITH ACCURACY SCORE
# ==========================================
@st.cache_resource
def load_diabetes_model():
    url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
    cols = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DPF', 'Age', 'Outcome']
    df = pd.read_csv(url, names=cols)
    X = df[['Glucose', 'BloodPressure', 'BMI', 'Age']]
    y = df['Outcome']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test)) * 100
    return model, round(acc, 1)

@st.cache_resource
def load_heart_model():
    url = "https://raw.githubusercontent.com/sharmaroshan/Heart-UCI-Dataset/master/heart.csv"
    df = pd.read_csv(url)
    X = df[['age', 'cp', 'trestbps', 'chol', 'thalach', 'oldpeak']]
    y = df['target']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test)) * 100
    return model, round(acc, 1)

@st.cache_resource
def load_cancer_model():
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    X = df[['mean radius', 'mean texture', 'mean perimeter', 'mean area']]
    y = data.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test)) * 100
    return model, round(acc, 1)

def create_report(disease, inputs_dict, status, risk_pct, advice):
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    report = f"""==================================================
        SMART CLINICAL AI DIAGNOSTIC REPORT
==================================================
Date & Time   : {now}
Patient Name  : {patient_name}
Gender        : {patient_gender}
Test Module   : {disease}
--------------------------------------------------
ENTERED PARAMETERS:
"""
    for k, v in inputs_dict.items():
        report += f"- {k}: {v}\n"
    report += f"""--------------------------------------------------
AI PREDICTION RESULT : {status}
RISK SCORE           : {risk_pct:.1f}%
RECOMMENDATION       : {advice}
==================================================
Disclaimer: AI-assisted screening tool. Always consult
a licensed medical doctor for final diagnosis.
"""
    return report

# ==========================================
# 1. DIABETES MODULE
# ==========================================
if selected_disease == "Diabetes Prediction (Lab Report)":
    model, acc = load_diabetes_model()
    st.markdown(f"""
    <div class="metric-card">
        <h3>Diabetes Diagnostic Module &nbsp;|&nbsp; <span style="color:#2c5364;">AI Model Accuracy: {acc}%</span></h3>
        <p>Enter clinical blood glucose and body metrics below (use Sidebar BMI Calculator if needed).</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        glucose = st.number_input("Glucose Level (mg/dL):", 0, 300, 105)
        bmi = st.number_input("Body Mass Index (BMI):", 0.0, 70.0, float(calc_bmi))
    with col2:
        bp = st.number_input("Blood Pressure (mm Hg):", 0, 200, 72)
        age = st.number_input("Age (Years):", 1, 120, 30)

    if st.button("Analyze Diabetes Risk"):
        proba = model.predict_proba([[glucose, bp, bmi, age]])[0]
        risk_pct = proba[1] * 100
        
        st.subheader("Diagnostic Result & Probability")
        st.progress(int(risk_pct))
        
        if risk_pct >= 50:
            status = "HIGH RISK (Positive)"
            advice = "High blood sugar risk detected. Consult an endocrinologist and monitor fasting glucose."
            st.markdown(f'<div class="danger-box"><h4>{status} — Risk Score: {risk_pct:.1f}%</h4><p>{advice}</p></div>', unsafe_allow_html=True)
        else:
            status = "LOW RISK (Normal)"
            advice = "Parameters are within healthy limits. Maintain a balanced diet and regular exercise."
            st.markdown(f'<div class="safe-box"><h4>{status} — Risk Score: {risk_pct:.1f}%</h4><p>{advice}</p></div>', unsafe_allow_html=True)

        st.session_state.history.append({"Time": datetime.datetime.now().strftime("%H:%M"), "Patient": patient_name, "Test": "Diabetes", "Result": status, "Risk %": f"{risk_pct:.1f}%"})

        st.subheader("Patient Metrics vs. Healthy Reference")
        chart_data = pd.DataFrame({
            "Patient Value": [glucose, bp, bmi],
            "Normal Reference": [100, 75, 22.0]
        }, index=["Glucose (mg/dL)", "Blood Pressure", "BMI"])
        st.bar_chart(chart_data)

        report_txt = create_report("Diabetes Prediction", {"Glucose": glucose, "BP": bp, "BMI": bmi, "Age": age}, status, risk_pct, advice)
        st.download_button("Download Official Medical Report (.txt)", report_txt, file_name=f"{patient_name}_Diabetes_Report.txt")

# ==========================================
# 2. HEART DISEASE MODULE
# ==========================================
elif selected_disease == "Heart Disease Prediction (Lab Report)":
    model, acc = load_heart_model()
    st.markdown(f"""
    <div class="metric-card">
        <h3>Cardiovascular Diagnostic Module &nbsp;|&nbsp; <span style="color:#2c5364;">AI Model Accuracy: {acc}%</span></h3>
        <p>Enter ECG and cardiovascular report parameters below.</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age (Years):", 1, 120, 35)
        cp = st.selectbox("Chest Pain Type (0=Typical, 1=Atypical, 2=Non-anginal, 3=Asymptomatic):", [0, 1, 2, 3], index=2)
        bp = st.number_input("Resting Blood Pressure (mm Hg):", 50, 250, 118)
    with col2:
        chol = st.number_input("Serum Cholesterol (mg/dL):", 100, 600, 185)
        thalach = st.number_input("Maximum Heart Rate Achieved:", 50, 250, 165)
        oldpeak = st.number_input("ST Depression (Oldpeak):", 0.0, 10.0, 0.2)

    if st.button("Analyze Heart Disease Risk"):
        proba = model.predict_proba([[age, cp, bp, chol, thalach, oldpeak]])[0]
        risk_pct = proba[0] * 100
        
        st.subheader("Diagnostic Result & Probability")
        st.progress(int(risk_pct))
        
        if risk_pct >= 50:
            status = "HIGH RISK (Heart Issue)"
            advice = "Cardiovascular risk indicators elevated. Please consult a cardiologist for an ECG/Echocardiogram."
            st.markdown(f'<div class="danger-box"><h4>{status} — Risk Score: {risk_pct:.1f}%</h4><p>{advice}</p></div>', unsafe_allow_html=True)
        else:
            status = "LOW RISK (Normal)"
            advice = "Cardiovascular parameters appear normal. Keep up regular cardio activity."
            st.markdown(f'<div class="safe-box"><h4>{status} — Risk Score: {risk_pct:.1f}%</h4><p>{advice}</p></div>', unsafe_allow_html=True)

        st.session_state.history.append({"Time": datetime.datetime.now().strftime("%H:%M"), "Patient": patient_name, "Test": "Heart Disease", "Result": status, "Risk %": f"{risk_pct:.1f}%"})

        st.subheader("Patient Metrics vs. Healthy Reference")
        chart_data = pd.DataFrame({
            "Patient Value": [bp, chol, thalach],
            "Normal Reference": [120, 180, 165]
        }, index=["Blood Pressure", "Cholesterol", "Max Heart Rate"])
        st.bar_chart(chart_data)

        report_txt = create_report("Heart Disease Prediction", {"Age": age, "Chest Pain": cp, "BP": bp, "Cholesterol": chol, "Max HR": thalach, "ST Depression": oldpeak}, status, risk_pct, advice)
        st.download_button("Download Official Medical Report (.txt)", report_txt, file_name=f"{patient_name}_Heart_Report.txt")

# ==========================================
# 3. BREAST CANCER MODULE
# ==========================================
elif selected_disease == "Breast Cancer Prediction (Biopsy)":
    model, acc = load_cancer_model()
    st.markdown(f"""
    <div class="metric-card">
        <h3>Oncology / Breast Cancer Module &nbsp;|&nbsp; <span style="color:#2c5364;">AI Model Accuracy: {acc}%</span></h3>
        <p>Enter cell nuclei measurements from biopsy lab report.</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        radius = st.number_input("Mean Radius:", 0.0, 50.0, 12.0)
        texture = st.number_input("Mean Texture:", 0.0, 50.0, 15.0)
    with col2:
        perimeter = st.number_input("Mean Perimeter:", 0.0, 250.0, 78.0)
        area = st.number_input("Mean Area:", 0.0, 2500.0, 450.0)

    if st.button("Analyze Biopsy Report"):
        proba = model.predict_proba([[radius, texture, perimeter, area]])[0]
        risk_pct = proba[0] * 100
        
        st.subheader("Diagnostic Result & Probability")
        st.progress(int(risk_pct))
        
        if risk_pct >= 50:
            status = "HIGH RISK (Malignant)"
            advice = "Biopsy cell measurements indicate malignancy. Immediate oncology specialist consultation required."
