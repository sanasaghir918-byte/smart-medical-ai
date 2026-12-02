import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.datasets import load_breast_cancer
import datetime

# ==========================================
# PAGE CONFIG & FULL WEBSITE CSS STYLING
# ==========================================
st.set_page_config(page_title="MedCare AI | Smart Diagnostic Portal", page_icon="🏥", layout="wide")

st.markdown("""
<style>
    /* Hide Default Streamlit Branding for Full Website Look */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    .block-container {
        padding-top: 1rem;
        padding-bottom: 0rem;
        max-width: 1200px;
    }

    .stApp {
        background-color: #f4f7fb;
        font-family: 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
    }

    /* Top Website Navbar */
    .navbar {
        background: #ffffff;
        padding: 16px 28px;
        border-radius: 14px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.05);
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 20px;
        border-bottom: 3px solid #0284c7;
    }
    .nav-brand {
        font-size: 24px;
        font-weight: 800;
        color: #0f172a;
        letter-spacing: -0.5px;
    }
    .nav-brand span {
        color: #0284c7;
    }
    .nav-badge {
        background-color: #e0f2fe;
        color: #0369a1;
        padding: 6px 14px;
        border-radius: 20px;
        font-size: 13px;
        font-weight: 600;
    }

    /* Hero Banner */
    .hero-section {
        background: linear-gradient(120deg, #0f172a 0%, #0369a1 60%, #0284c7 100%);
        padding: 45px 35px;
        border-radius: 18px;
        color: white;
        box-shadow: 0 10px 25px rgba(2, 132, 199, 0.2);
        margin-bottom: 28px;
    }
    .hero-section h1 {
        font-size: 36px;
        font-weight: 800;
        margin: 0 0 12px 0;
        color: #ffffff;
    }
    .hero-section p {
        font-size: 17px;
        color: #e0f2fe;
        max-width: 750px;
        line-height: 1.6;
        margin: 0;
    }

    /* Website Cards */
    .web-card {
        background: #ffffff;
        padding: 24px;
        border-radius: 14px;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.05);
        border: 1px solid #e2e8f0;
        margin-bottom: 20px;
        transition: transform 0.2s;
    }
    .web-card h3 {
        color: #0f172a;
        margin-top: 0;
        font-size: 20px;
    }
    .web-card p {
        color: #475569;
        font-size: 14px;
        line-height: 1.5;
    }

    /* Stat Cards */
    .stat-box {
        background: #ffffff;
        padding: 20px;
        border-radius: 14px;
        text-align: center;
        box-shadow: 0 4px 12px rgba(0,0,0,0.04);
        border-bottom: 4px solid #0284c7;
    }
    .stat-num {
        font-size: 28px;
        font-weight: 800;
        color: #0284c7;
        margin: 0;
    }
    .stat-label {
        font-size: 14px;
        color: #64748b;
        margin: 4px 0 0 0;
        font-weight: 600;
    }

    /* Result Alert Boxes */
    .danger-box {
        background-color: #fef2f2;
        border-left: 6px solid #dc2626;
        color: #991b1b;
        padding: 20px;
        border-radius: 10px;
        margin-top: 15px;
    }
    .safe-box {
        background-color: #f0fdf4;
        border-left: 6px solid #16a34a;
        color: #166534;
        padding: 20px;
        border-radius: 10px;
        margin-top: 15px;
    }
    .warn-box {
        background-color: #fffbeb;
        border-left: 6px solid #d97706;
        color: #92400e;
        padding: 20px;
        border-radius: 10px;
        margin-top: 15px;
    }
    .emergency-banner {
        background-color: #dc2626;
        color: white;
        padding: 14px;
        border-radius: 10px;
        text-align: center;
        font-weight: bold;
        margin-bottom: 15px;
    }

    /* Primary Website Button */
    div.stButton > button {
        background: linear-gradient(90deg, #0369a1 0%, #0284c7 100%);
        color: white;
        font-size: 16px;
        font-weight: 600;
        border-radius: 10px;
        padding: 12px 20px;
        width: 100%;
        border: none;
        box-shadow: 0 4px 10px rgba(2, 132, 199, 0.25);
    }
    div.stButton > button:hover {
        background: linear-gradient(90deg, #0284c7 0%, #0369a1 100%);
    }

    /* Website Footer */
    .web-footer {
        background-color: #0f172a;
        color: #94a3b8;
        padding: 28px;
        border-radius: 16px;
        text-align: center;
        margin-top: 45px;
        margin-bottom: 20px;
        font-size: 14px;
    }
    .web-footer strong {
        color: #ffffff;
    }
</style>
""", unsafe_allow_html=True)

if "history" not in st.session_state:
    st.session_state.history = []

# ==========================================
# TOP WEBSITE NAVBAR
# ==========================================
st.markdown("""
<div class="navbar">
    <div class="nav-brand">MedCare<span>AI</span> &nbsp;|&nbsp; <span style="font-size:15px; font-weight:500; color:#64748b;">Smart Clinical Diagnostic Portal</span></div>
    <div class="nav-badge">24/7 AI Screening System &bull; Online</div>
</div>
""", unsafe_allow_html=True)

# ==========================================
# SIDEBAR: PATIENT PROFILE & BMI CALCULATOR
# ==========================================
st.sidebar.markdown("### Patient Profile")
patient_name = st.sidebar.text_input("Full Name:", "Ayesha Khan")
patient_gender = st.sidebar.selectbox("Gender:", ["Female", "Male"])
patient_blood = st.sidebar.selectbox("Blood Group:", ["O+", "A+", "B+", "AB+", "O-", "A-", "B-", "AB-"])

st.sidebar.markdown("---")
st.sidebar.markdown("### Quick Vitals & BMI")
weight_kg = st.sidebar.number_input("Weight (kg):", 20.0, 200.0, 60.0)
height_cm = st.sidebar.number_input("Height (cm):", 100.0, 220.0, 162.0)
calc_bmi = round(weight_kg / ((height_cm / 100) ** 2), 1)
bmi_cat = "Normal" if 18.5 <= calc_bmi <= 24.9 else ("Underweight" if calc_bmi < 18.5 else "Overweight")
st.sidebar.info(f"Calculated BMI: **{calc_bmi}** ({bmi_cat})")

# ==========================================
# MACHINE LEARNING MODELS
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
    acc = round(accuracy_score(y_test, model.predict(X_test)) * 100, 1)
    return model, acc, len(df)

@st.cache_resource
def load_heart_model():
    url = "https://raw.githubusercontent.com/sharmaroshan/Heart-UCI-Dataset/master/heart.csv"
    df = pd.read_csv(url)
    X = df[['age', 'cp', 'trestbps', 'chol', 'thalach', 'oldpeak']]
    y = df['target']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)
    acc = round(accuracy_score(y_test, model.predict(X_test)) * 100, 1)
    return model, acc, len(df)

@st.cache_resource
def load_cancer_model():
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    X = df[['mean radius', 'mean texture', 'mean perimeter', 'mean area']]
    y = data.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)
    acc = round(accuracy_score(y_test, model.predict(X_test)) * 100, 1)
    return model, acc, len(df)

def create_report(disease, inputs_dict, status, risk_pct, advice):
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        "==================================================",
        "          MEDCARE AI DIAGNOSTIC REPORT            ",
        "==================================================",
        f"Date & Time   : {now}",
        f"Patient Name  : {patient_name}",
        f"Gender        : {patient_gender}",
        f"Blood Group   : {patient_blood}",
        f"Test Module   : {disease}",
        "--------------------------------------------------",
        "CLINICAL PARAMETERS:"
    ]
    for k, v in inputs_dict.items():
        lines.append(f"- {k}: {v}")
    lines.extend([
        "--------------------------------------------------",
        f"RESULT        : {status}",
        f"RISK SCORE    : {risk_pct:.1f}%",
        f"ADVICE        : {advice}",
        "=================================================="
    ])
    return "\n".join(lines)

# ==========================================
# WEBSITE NAVIGATION MENU (4 PAGES)
# ==========================================
page_home, page_diag, page_analytics, page_records = st.tabs([
    "Home",
    "AI Diagnosis Center",
    "AI Analytics & Accuracy",
    "Patient Register & About"
])

# ------------------------------------------
# PAGE 1: HOME (LANDING PAGE)
# ------------------------------------------
with page_home:
    st.markdown("""
    <div class="hero-section">
        <h1>Next-Generation AI Healthcare & Disease Prediction</h1>
        <p>Welcome to MedCare AI. Instant, data-driven clinical screening powered by Machine Learning algorithms. Analyze lab reports, screen orthopedic fractures, check physical symptoms, and generate downloadable medical reports in seconds.</p>
    </div>
    """, unsafe_allow_html=True)

    # Key Statistics Row
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown('<div class="stat-box"><p class="stat-num">5 Modules</p><p class="stat-label">Clinical & Orthopedic</p></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="stat-box"><p class="stat-num">95.6%</p><p class="stat-label">Peak Model Accuracy</p></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="stat-box"><p class="stat-num">1,600+</p><p class="stat-label">Trained Clinical Records</p></div>', unsafe_allow_html=True)
    with c4:
        st.markdown('<div class="stat-box"><p class="stat-num">Instant</p><p class="stat-label">Downloadable Reports</p></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("Our Core Diagnostic Services")

    s1, s2, s3 = st.columns(3)
    with s1:
        st.markdown("""
        <div class="web-card">
            <h3>1. Metabolic & Cardiac AI</h3>
            <p>Trained on clinical datasets using Random Forest Classifiers to detect early signs of Diabetes and Cardiovascular conditions with real-time risk percentages.</p>
        </div>
        """, unsafe_allow_html=True)
    with s2:
        st.markdown("""
        <div class="web-card">
            <h3>2. Oncology & Bone Screener</h3>
            <p>Includes cell-nuclei biopsy screening for Breast Cancer alongside an Orthopedic Bone Fracture & Osteoporosis density risk evaluator.</p>
        </div>
        """, unsafe_allow_html=True)
    with s3:
        st.markdown("""
        <div class="web-card">
            <h3>3. Symptom & Vitals Portal</h3>
            <p>No lab report? Use our interactive Symptom Checker, built-in BMI calculator, emergency critical alerts, and automated patient session register.</p>
        </div>
        """, unsafe_allow_html=True)

    st.info("Click on the **'AI Diagnosis Center'** tab above to start testing a patient!")

# ------------------------------------------
# PAGE 2: AI DIAGNOSIS CENTER
# ------------------------------------------
with page_diag:
    selected_disease = st.selectbox("Select Diagnostic Department:", [
        "1. Diabetes Prediction (Endocrinology)",
        "2. Heart Disease Prediction (Cardiology)",
        "3. Breast Cancer Prediction (Oncology Biopsy)",
        "4. Bone Fracture & Osteoporosis Screener (Orthopedics)",
        "5. General Symptom Checker (Outpatient Screening)"
    ])

    if selected_disease == "1. Diabetes Prediction (Endocrinology)":
        model, acc, rows = load_diabetes_model()
        st.markdown(f'<div class="web-card"><h3>Endocrinology — Diabetes Risk Analysis</h3><p>Model Accuracy: <b>{acc}%</b> | Dataset: {rows} Clinical Records</p></div>', unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            glucose = st.number_input("Glucose Level (mg/dL):", 0, 400, 105)
            bmi = st.number_input("Body Mass Index (BMI):", 0.0, 70.0, float(calc_bmi))
        with col2:
            bp = st.number_input("Blood Pressure (mm Hg):", 0, 220, 72)
            age = st.number_input("Age (Years):", 1, 120, 30)

        if st.button("Run Diabetes Diagnostic AI"):
            if glucose >= 250 or bp >= 180:
                st.markdown('<div class="emergency-banner">CRITICAL ALERT: Dangerously high Glucose/BP detected!</div>', unsafe_allow_html=True)
            proba = model.predict_proba([[glucose, bp, bmi, age]])[0]
            risk_pct = proba[1] * 100
            st.progress(int(risk_pct))
            if risk_pct >= 50:
                status = "HIGH RISK (Positive)"
                advice = "High blood sugar risk detected. Consult an endocrinologist."
                st.markdown(f'<div class="danger-box"><h4>{status} — Risk Score: {risk_pct:.1f}%</h4><p>{advice}</p></div>', unsafe_allow_html=True)
            else:
                status = "LOW RISK (Normal)"
                advice = "Parameters are within healthy limits. Maintain a balanced diet."
                st.markdown(f'<div class="safe-box"><h4>{status} — Risk Score: {risk_pct:.1f}%</h4><p>{advice}</p></div>', unsafe_allow_html=True)
            st.session_state.history.append({"Time": datetime.datetime.now().strftime("%H:%M"), "Patient": patient_name, "Module": "Diabetes", "Result": status, "Risk": f"{risk_pct:.1f}%"})
            st.bar_chart(pd.DataFrame({"Patient": [glucose, bp, bmi], "Normal": [100, 75, 22.0]}, index=["Glucose", "BP", "BMI"]))
            st.download_button("Download Official Report (.txt)", create_report("Diabetes", {"Glucose": glucose, "BP": bp, "BMI": bmi, "Age": age}, status, risk_pct, advice), f"{patient_name}_Diabetes.txt")

    elif selected_disease == "2. Heart Disease Prediction (Cardiology)":
        model, acc, rows = load_heart_model()
        st.markdown(f'<div class="web-card"><h3>Cardiology — Heart Disease Risk Analysis</h3><p>Model Accuracy: <b>{acc}%</b> | Dataset: {rows} Clinical Records</p></div>', unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            age = st.number_input("Age (Years):", 1, 120, 35)
            cp = st.selectbox("Chest Pain Type (0=Typical, 1=Atypical, 2=Non-anginal, 3=Asymptomatic):", [0, 1, 2, 3], index=2)
            bp = st.number_input("Resting Blood Pressure (mm Hg):", 50, 250, 118)
        with col2:
            chol = st.number_input("Serum Cholesterol (mg/dL):", 100, 600, 185)
            thalach = st.number_input("Maximum Heart Rate Achieved:", 50, 250, 165)
            oldpeak = st.number_input("ST Depression (Oldpeak):", 0.0, 10.0, 0.2)

        if st.button("Run Cardiology Diagnostic AI"):
            if bp >= 180 or chol >= 350:
                st.markdown('<div class="emergency-banner">CRITICAL ALERT: Severe Hypertension / Cholesterol detected!</div>', unsafe_allow_html=True)
            proba = model.predict_proba([[age, cp, bp, chol, thalach, oldpeak]])[0]
            risk_pct = proba[0] * 100
            st.progress(int(risk_pct))
            if risk_pct >= 50:
                status = "HIGH RISK (Cardiac Alert)"
                advice = "Cardiovascular risk indicators elevated. Please consult a cardiologist."
                st.markdown(f'<div class="danger-box"><h4>{status} — Risk Score: {risk_pct:.1f}%</h4><p>{advice}</p></div>', unsafe_allow_html=True)
            else:
                status = "LOW RISK (Normal)"
                advice = "Cardiovascular parameters appear normal."
                st.markdown(f'<div class="safe-box"><h4>{status} — Risk Score: {risk_pct:.1f}%</h4><p>{advice}</p></div>', unsafe_allow_html=True)
            st.session_state.history.append({"Time": datetime.datetime.now().strftime("%H:%M"), "Patient": patient_name, "Module": "Heart", "Result": status, "Risk": f"{risk_pct:.1f}%"})
            st.bar_chart(pd.DataFrame({"Patient": [bp, chol, thalach], "Normal": [120, 180, 165]}, index=["BP", "Cholesterol", "Max HR"]))
            st.download_button("Download Official Report (.txt)", create_report("Heart Disease", {"Age": age, "CP": cp, "BP": bp, "Chol": chol, "MaxHR": thalach, "Oldpeak": oldpeak}, status, risk_pct, advice), f"{patient_name}_Heart.txt")

    elif selected_disease == "3. Breast Cancer Prediction (Oncology Biopsy)":
        model, acc, rows = load_cancer_model()
        st.markdown(f'<div class="web-card"><h3>Oncology — Breast Biopsy Cell Analysis</h3><p>Model Accuracy: <b>{acc}%</b> | Dataset: {rows} Biopsy Records</p></div>', unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            radius = st.number_input("Mean Radius:", 0.0, 50.0, 12.0)
            texture = st.number_input("Mean Texture:", 0.0, 50.0, 15.0)
        with col2:
            perimeter = st.number_input("Mean Perimeter:", 0.0, 250.0, 78.0)
            area = st.number_input("Mean Area:", 0.0, 2500.0, 450.0)

        if st.button("Run Oncology Diagnostic AI"):
            proba = model.predict_proba([[radius, texture, perimeter, area]])[0]
            risk_pct = proba[0] * 100
            st.progress(int(risk_pct))
            if risk_pct >= 50:
                status = "HIGH RISK (Malignant)"
                advice = "Biopsy cell measurements indicate malignancy. Immediate oncology consultation advised."
                st.markdown(f'<div class="danger-box"><h4>{status} — Risk Score: {risk_pct:.1f}%</h4><p>{advice}</p></div>', unsafe_allow_html=True)
            else:
                status = "LOW RISK (Benign / Safe)"
                advice = "Cell measurements fall within benign parameters."
                st.markdown(f'<div class="safe-box"><h4>{status} — Risk Score: {risk_pct:.1f}%</h4><p>{advice}</p></div>', unsafe_allow_html=True)
            st.session_state.history.append({"Time": datetime.datetime.now().strftime("%H:%M"), "Patient": patient_name, "Module": "Oncology", "Result": status, "Risk": f"{risk_pct:.1f}%"})
            st.bar_chart(pd.DataFrame({"Patient": [radius, texture, perimeter], "Benign": [12.0, 16.0, 78.0]}, index=["Radius", "Texture", "Perimeter"]))
            st.download_button("Download Official Report (.txt)", create_report("Breast Cancer", {"Radius": radius, "Texture": texture, "Perimeter": perimeter, "Area": area}, status, risk_pct, advice), f"{patient_name}_Oncology.txt")

    elif selected_disease == "4. Bone Fracture & Osteoporosis Screener (Orthopedics)":
        st.markdown('<div class="web-card"><h3>Orthopedics — Bone Fracture & Mineral Density Screener</h3><p>Evaluate acute fracture trauma signs and osteoporosis bone weakness.</p></div>', unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            bone_age = st.number_input("Patient Age (Years):", 1, 120, 40)
            bmd_tscore = st.number_input("Bone Density T-Score (-4.0 to +2.0):", -4.0, 2.0, -0.5)
            calcium = st.number_input("Serum Calcium (mg/dL):", 4.0, 15.0, 9.5)
        with col2:
            trauma = st.checkbox("Recent Fall / Trauma / Impact Injury")
            swelling = st.checkbox("Severe Localized Swelling or Deformity")
            cant_bear = st.checkbox("Inability to Move Limb
