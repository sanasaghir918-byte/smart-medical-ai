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
st.set_page_config(page_title="Smart Clinical AI Mega Suite", page_icon="🏥", layout="wide")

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
        margin-bottom: 20px;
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
    .emergency-banner {
        background-color: #b71c1c;
        color: white;
        padding: 14px;
        border-radius: 10px;
        text-align: center;
        font-weight: bold;
        font-size: 16px;
        margin-bottom: 15px;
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

# Session State for Patient History Log
if "history" not in st.session_state:
    st.session_state.history = []

# Custom HTML Header
st.markdown("""
<div class="main-header">
    <h1>Smart Clinical AI & Multi-Disease Diagnostic Suite</h1>
    <p>AI Disease Prediction, Bone Fracture Screener, Symptom Checker, Vitals Calculator & Report Generator</p>
</div>
""", unsafe_allow_html=True)

# ==========================================
# SIDEBAR: PATIENT PROFILE & VITALS TOOLS
# ==========================================
st.sidebar.header("Patient Registration")
patient_name = st.sidebar.text_input("Patient Full Name:", "Ayesha Khan")
patient_gender = st.sidebar.selectbox("Gender:", ["Female", "Male"])
patient_blood = st.sidebar.selectbox("Blood Group:", ["O+", "A+", "B+", "AB+", "O-", "A-", "B-", "AB-"])

st.sidebar.markdown("---")
st.sidebar.subheader("Quick BMI Calculator")
weight_kg = st.sidebar.number_input("Weight (kg):", 20.0, 200.0, 60.0)
height_cm = st.sidebar.number_input("Height (cm):", 100.0, 220.0, 162.0)
calc_bmi = round(weight_kg / ((height_cm / 100) ** 2), 1)
bmi_cat = "Normal" if 18.5 <= calc_bmi <= 24.9 else ("Underweight" if calc_bmi < 18.5 else "Overweight/Obese")
st.sidebar.info(f"BMI: **{calc_bmi}** ({bmi_cat})")

# ==========================================
# AI MODELS WITH ACCURACY & DATASET INFO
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
    return model, round(acc, 1), len(df)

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
    return model, round(acc, 1), len(df)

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
    return model, round(acc, 1), len(df)

def create_report(disease, inputs_dict, status, risk_pct, advice):
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    report = f"""==================================================
        SMART CLINICAL AI DIAGNOSTIC REPORT
==================================================
Date & Time   : {now}
Patient Name  : {patient_name}
Gender        : {patient_gender}
Blood Group   : {patient_blood}
Test Module   : {disease}
--------------------------------------------------
CLINICAL / SCREENING PARAMETERS:
"""
    for k, v in inputs_dict.items():
        report += f"- {k}: {v}\n"
    report += f"""--------------------------------------------------
DIAGNOSTIC RESULT    : {status}
ESTIMATED RISK SCORE : {risk_pct:.1f}%
MEDICAL ADVICE       : {advice}
==================================================
Disclaimer: AI-assisted screening tool. Please consult
a certified doctor for clinical confirmation.
"""
    return report

# ==========================================
# TOP NAVIGATION TABS
# ==========================================
tab1, tab2, tab3 = st.tabs([
    "Diagnostic Modules (5 Tests)",
    "AI Model Performance & Analytics",
    "Patient History Register"
])

# ==========================================
# TAB 1: DIAGNOSTIC MODULES
# ==========================================
with tab1:
    selected_disease = st.selectbox(
        "Choose Diagnostic Module:",
        [
            "1. Diabetes Prediction (Lab Report)",
            "2. Heart Disease Prediction (Lab Report)",
            "3. Breast Cancer Prediction (Biopsy Report)",
            "4. Bone Fracture & Osteoporosis Risk Screener",
            "5. General Symptom Checker (No Lab Report)"
        ]
    )

    # --- MODULE 1: DIABETES ---
    if selected_disease == "1. Diabetes Prediction (Lab Report)":
        model, acc, rows = load_diabetes_model()
        st.markdown(f"""
        <div class="metric-card">
            <h3>Diabetes Diagnostic Module &nbsp;|&nbsp; <span style="color:#2c5364;">AI Accuracy: {acc}% ({rows} Patient Records)</span></h3>
            <p>Enter blood glucose and body metrics below for instant AI risk scoring.</p>
        </div>
        """, unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            glucose = st.number_input("Glucose Level (mg/dL):", 0, 400, 105)
            bmi = st.number_input("Body Mass Index (BMI):", 0.0, 70.0, float(calc_bmi))
        with col2:
            bp = st.number_input("Blood Pressure (mm Hg):", 0, 220, 72)
            age = st.number_input("Age (Years):", 1, 120, 30)

        if st.button("Analyze Diabetes Risk"):
            if glucose >= 250 or bp >= 180:
                st.markdown('<div class="emergency-banner">CRITICAL ALERT: Dangerously high Glucose/BP detected! Seek immediate medical care.</div>', unsafe_allow_html=True)

            proba = model.predict_proba([[glucose, bp, bmi, age]])[0]
            risk_pct = proba[1] * 100
            st.progress(int(risk_pct))

            if risk_pct >= 50:
                status = "HIGH RISK (Positive)"
                advice = "High blood sugar risk detected. Consult an endocrinologist and get an HbA1c test."
                st.markdown(f'<div class="danger-box"><h4>{status} — Risk Score: {risk_pct:.1f}%</h4><p>{advice}</p></div>', unsafe_allow_html=True)
            else:
                status = "LOW RISK (Normal)"
                advice = "Parameters are within healthy limits. Maintain a balanced diet and regular physical activity."
                st.markdown(f'<div class="safe-box"><h4>{status} — Risk Score: {risk_pct:.1f}%</h4><p>{advice}</p></div>', unsafe_allow_html=True)

            st.session_state.history.append({"Time": datetime.datetime.now().strftime("%H:%M"), "Patient": patient_name, "Blood": patient_blood, "Module": "Diabetes", "Result": status, "Risk": f"{risk_pct:.1f}%"})

            chart_data = pd.DataFrame({"Patient Value": [glucose, bp, bmi], "Normal Reference": [100, 75, 22.0]}, index=["Glucose", "Blood Pressure", "BMI"])
            st.bar_chart(chart_data)

            report_txt = create_report("Diabetes Prediction", {"Glucose": glucose, "BP": bp, "BMI": bmi, "Age": age}, status, risk_pct, advice)
            st.download_button("Download Medical Report (.txt)", report_txt, file_name=f"{patient_name}_Diabetes_Report.txt")

    # --- MODULE 2: HEART DISEASE ---
    elif selected_disease == "2. Heart Disease Prediction (Lab Report)":
        model, acc, rows = load_heart_model()
        st.markdown(f"""
        <div class="metric-card">
            <h3>Cardiovascular Diagnostic Module &nbsp;|&nbsp; <span style="color:#2c5364;">AI Accuracy: {acc}% ({rows} Patient Records)</span></h3>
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
            if bp >= 180 or chol >= 350:
                st.markdown('<div class="emergency-banner">CRITICAL ALERT: Severe Hypertension / Cholesterol detected! Consult a cardiologist urgently.</div>', unsafe_allow_html=True)

            proba = model.predict_proba([[age, cp, bp, chol, thalach, oldpeak]])[0]
            risk_pct = proba[0] * 100
            st.progress(int(risk_pct))

            if risk_pct >= 50:
                status = "HIGH RISK (Cardiac Alert)"
                advice = "Cardiovascular risk indicators elevated. Please consult a cardiologist for an ECG/Echocardiogram."
                st.markdown(f'<div class="danger-box"><h4>{status} — Risk Score: {risk_pct:.1f}%</h4><p>{advice}</p></div>', unsafe_allow_html=True)
            else:
                status = "LOW RISK (Normal)"
                advice = "Cardiovascular parameters appear normal. Keep up regular cardio activity."
                st.markdown(f'<div class="safe-box"><h4>{status} — Risk Score: {risk_pct:.1f}%</h4><p>{advice}</p></div>', unsafe_allow_html=True)

            st.session_state.history.append({"Time": datetime.datetime.now().strftime("%H:%M"), "Patient": patient_name, "Blood": patient_blood, "Module": "Heart Disease", "Result": status, "Risk": f"{risk_pct:.1f}%"})

            chart_data = pd.DataFrame({"Patient Value": [bp, chol, thalach], "Normal Reference": [120, 180, 165]}, index=["Blood Pressure", "Cholesterol", "Max Heart Rate"])
            st.bar_chart(chart_data)

            report_txt = create_report("Heart Disease Prediction", {"Age": age, "Chest Pain": cp, "BP": bp, "Cholesterol": chol, "Max HR": thalach, "ST Depression": oldpeak}, status, risk_pct, advice)
            st.download_button("Download Medical Report (.txt)", report_txt, file_name=f"{patient_name}_Heart_Report.txt")

    # --- MODULE 3: BREAST CANCER ---
    elif selected_disease == "3. Breast Cancer Prediction (Biopsy Report)":
        model, acc, rows = load_cancer_model()
        st.markdown(f"""
        <div class="metric-card">
            <h3>Oncology / Breast Cancer Module &nbsp;|&nbsp; <span style="color:#2c5364;">AI Accuracy: {acc}% ({rows} Biopsy Records)</span></h3>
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
            st.progress(int(risk_pct))

            if risk_pct >= 50:
                status = "HIGH RISK (Malignant)"
                advice = "Biopsy cell measurements indicate malignancy. Immediate oncology specialist consultation required."
                st.markdown(f'<div class="danger-box"><h4>{status} — Risk Score: {risk_pct:.1f}%</h4><p>{advice}</p></div>', unsafe_allow_html=True)
            else:
                status = "LOW RISK (Benign / Safe)"
                advice = "Cell measurements fall within benign parameters. Continue routine checkups."
                st.markdown(f'<div class="safe-box"><h4>{status} — Risk Score: {risk_pct:.1f}%</h4><p>{advice}</p></div>', unsafe_allow_html=True)

            st.session_state.history.append({"Time": datetime.datetime.now().strftime("%H:%M"), "Patient": patient_name, "Blood": patient_blood, "Module": "Breast Cancer", "Result": status, "Risk": f"{risk_pct:.1f}%"})

            chart_data = pd.DataFrame({"Patient Value": [radius, texture, perimeter], "Benign Reference": [12.0, 16.0, 78.0]}, index=["Mean Radius", "Mean Texture", "Mean Perimeter"])
            st.bar_chart(chart_data)

            report_txt = create_report("Breast Cancer Prediction", {"Radius": radius, "Texture": texture, "Perimeter": perimeter, "Area": area}, status, risk_pct, advice)
            st.download_button("Download Medical Report (.txt)", report_txt, file_name=f"{patient_name}_Oncology_Report.txt")

    # --- MODULE 4: BONE FRACTURE & OSTEOPOROSIS SCREENER ---
    elif selected_disease == "4. Bone Fracture & Osteoporosis Risk Screener":
        st.markdown("""
        <div class="metric-card">
            <h3>Orthopedic Bone Fracture & Density Screener</h3>
            <p>Evaluate acute fracture signs and bone weakness (Osteoporosis) risk.</p>
        </div>
        """, unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            bone_age = st.number_input("Patient Age (Years):", 1, 120, 40)
            bmd_tscore = st.number_input("Bone Density T-Score (-4.0 to +2.0):", -4.0, 2.0, -0.5)
            calcium = st.number_input("Serum Calcium (mg/dL):", 4.0, 15.0, 9.5)
        with col2:
            trauma = st.checkbox("Recent Fall / Trauma / Impact Injury")
            swelling = st.checkbox("Severe Localized Swelling, Bruising, or Deformity")
            cant_bear = st.checkbox("Inability to Move Limb or Bear Weight")

        if st.button("Assess Fracture & Bone Risk"):
            acute_signs = sum([trauma, swelling, cant_bear])
            if acute_signs >= 2:
                status = "HIGH SUSPICION OF ACUTE FRACTURE"
                risk_pct = 90.0
                advice = "Strong clinical signs of bone fracture. Immobilize the area immediately and get an X-Ray / Orthopedic emergency checkup."
                st.markdown(f'<div class="danger-box"><h4>{status} — Risk Score: {risk_pct:.0f}%</h4><p>{advice}</p></div>', unsafe_allow_html=True)
            elif bmd_tscore <= -2.5 or (bone_age >= 60 and calcium < 8.5):
                status = "HIGH OSTEOPOROSIS / FRACTURE RISK"
                risk_pct = 75.0
                advice = "Low bone mineral density detected (Osteoporosis range). High risk of fragility fractures; consult an orthopedic doctor for Vitamin D & Calcium therapy."
                st.markdown(f'<div class="warn-box"><h4>{status} — Risk Score: {risk_pct:.0f}%</h4><p>{advice}</p></div>', unsafe_allow_html=True)
            else:
                status = "LOW RISK (Healthy Bone Status)"
                risk_pct = 15.0
                advice = "No acute fracture signs and bone density is within safe limits."
                st.markdown(f'<div class="safe-box"><h4>{status} — Risk Score: {risk_pct:.0f}%</h4><p>{advice}</p></div>', unsafe_allow_html=True)

            st.session_state.history.append({"Time": datetime.datetime.now().strftime("%H:%M"), "Patient": patient_name, "Blood": patient_blood, "Module": "Orthopedic/Fracture", "Result": status, "Risk": f"{risk_pct:.0f}%"})

            report_txt = create_report("Bone Fracture & Density Screener", {"Age": bone_age, "T-Score": bmd_tscore, "Calcium": calcium, "Trauma/Swelling Signs": acute_signs}, status, risk_pct, advice)
            st.download_button("Download Orthopedic Report (.txt)", report_txt, file_name=f"{patient_name}_Orthopedic_Report.txt")

    # --- MODULE 5: GENERAL SYMPTOM CHECKER ---
    elif selected_disease == "5. General Symptom Checker (No Lab Report)":
        st.markdown("""
        <div class="metric-card">
            <h3>General Symptom Screener &nbsp;|&nbsp; <span style="color:#2c5364;">For Patients Without Lab Reports</span></h3>
            <p>Tick the physical symptoms the patient is experiencing:</p>
        </div>
        """, unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Metabolic / Diabetes Indicators:**")
            s_thirst = st.checkbox("Excessive Thirst & Frequent Urination")
            s_weight = st.checkbox("Unexplained Sudden Weight Loss")
            s_fatigue = st.checkbox("Extreme Fatigue / Blurred Vision")
        with col2:
            st.markdown("**Cardiovascular / Heart Indicators:**")
            s_chest = st.checkbox("Chest Pain, Tightness, or Pressure")
            s_breath = st.checkbox("Shortness of Breath During Light Activity")
            s_dizzy = st.checkbox("Dizziness, Cold Sweats, or Irregular Heartbeat")

        if st.button("Evaluate Physical Symptoms"):
            d_score = sum([s_thirst, s_weight, s_fatigue])
            h_score = sum([s_chest, s_breath, s_dizzy])

            if h_score >= 2:
                status = "URGENT CARDIAC SCREENING ADVISED"
                risk_pct = 85.0
                advice = "Multiple heart-related symptoms detected. Recommend immediate ECG, Blood Pressure, and Lipid Profile tests."
                st.markdown(f'<div class="danger-box"><h4>{status}</h4><p>{ad
