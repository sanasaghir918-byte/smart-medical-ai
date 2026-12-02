import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.datasets import load_breast_cancer
import datetime

st.set_page_config(page_title="Smart Clinical AI Mega Suite", page_icon="🏥", layout="wide")

st.markdown("""
<style>
    .stApp {background-color: #f0f4f8; font-family: 'Segoe UI', sans-serif;}
    .main-header {
        background: linear-gradient(135deg, #0f2027 0%, #203a43 50%, #2c5364 100%);
        padding: 25px; border-radius: 16px; color: white; text-align: center;
        box-shadow: 0 6px 20px rgba(0,0,0,0.15); margin-bottom: 20px;
    }
    .main-header h1 {margin: 0; font-size: 28px; color: #ffffff;}
    .main-header p {margin: 8px 0 0 0; font-size: 15px; color: #cfd8dc;}
    .metric-card {
        background-color: #ffffff; padding: 18px; border-radius: 12px;
        border-top: 4px solid #2c5364; box-shadow: 0 3px 10px rgba(0,0,0,0.06); margin-bottom: 20px;
    }
    .danger-box {background: #ffebee; border-left: 6px solid #d32f2f; color: #b71c1c; padding: 18px; border-radius: 10px; margin-top: 15px;}
    .safe-box {background: #e8f5e9; border-left: 6px solid #388e3c; color: #1b5e20; padding: 18px; border-radius: 10px; margin-top: 15px;}
    .warn-box {background: #fff8e1; border-left: 6px solid #ffa000; color: #e65100; padding: 18px; border-radius: 10px; margin-top: 15px;}
    .emergency-banner {background: #b71c1c; color: white; padding: 12px; border-radius: 10px; text-align: center; font-weight: bold; margin-bottom: 15px;}
    div.stButton > button {
        background: linear-gradient(90deg, #203a43 0%, #2c5364 100%);
        color: white; font-size: 16px; font-weight: bold; border-radius: 10px; padding: 10px; width: 100%; border: none;
    }
</style>
""", unsafe_allow_html=True)

if "history" not in st.session_state:
    st.session_state.history = []

st.markdown("""
<div class="main-header">
    <h1>Smart Clinical AI & Multi-Disease Diagnostic Suite</h1>
    <p>AI Disease Prediction, Advanced Bone Fracture Screener, Symptom Checker & Reports</p>
</div>
""", unsafe_allow_html=True)

# SIDEBAR
st.sidebar.header("Patient Registration")
patient_name = st.sidebar.text_input("Patient Full Name:", "Ayesha Khan")
patient_gender = st.sidebar.selectbox("Gender:", ["Female", "Male"])
patient_blood = st.sidebar.selectbox("Blood Group:", ["O+", "A+", "B+", "AB+", "O-", "A-", "B-", "AB-"])

st.sidebar.markdown("---")
st.sidebar.subheader("Quick BMI Calculator")
weight_kg = st.sidebar.number_input("Weight (kg):", 20.0, 200.0, 60.0)
height_cm = st.sidebar.number_input("Height (cm):", 100.0, 220.0, 162.0)
calc_bmi = round(weight_kg / ((height_cm / 100) ** 2), 1)
bmi_cat = "Normal" if 18.5 <= calc_bmi <= 24.9 else ("Underweight" if calc_bmi < 18.5 else "Overweight")
st.sidebar.info(f"BMI: **{calc_bmi}** ({bmi_cat})")

# AI MODELS
@st.cache_resource
def load_diabetes_model():
    df = pd.read_csv("https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv",
                     names=['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DPF', 'Age', 'Outcome'])
    X_tr, X_te, y_tr, y_te = train_test_split(df[['Glucose', 'BloodPressure', 'BMI', 'Age']], df['Outcome'], test_size=0.2, random_state=42)
    m = RandomForestClassifier(random_state=42).fit(X_tr, y_tr)
    return m, round(accuracy_score(y_te, m.predict(X_te)) * 100, 1), len(df)

@st.cache_resource
def load_heart_model():
    df = pd.read_csv("https://raw.githubusercontent.com/sharmaroshan/Heart-UCI-Dataset/master/heart.csv")
    X_tr, X_te, y_tr, y_te = train_test_split(df[['age', 'cp', 'trestbps', 'chol', 'thalach', 'oldpeak']], df['target'], test_size=0.2, random_state=42)
    m = RandomForestClassifier(random_state=42).fit(X_tr, y_tr)
    return m, round(accuracy_score(y_te, m.predict(X_te)) * 100, 1), len(df)

@st.cache_resource
def load_cancer_model():
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    X_tr, X_te, y_tr, y_te = train_test_split(df[['mean radius', 'mean texture', 'mean perimeter', 'mean area']], data.target, test_size=0.2, random_state=42)
    m = RandomForestClassifier(random_state=42).fit(X_tr, y_tr)
    return m, round(accuracy_score(y_te, m.predict(X_te)) * 100, 1), len(df)

def create_report(disease, inputs_dict, status, risk_pct, advice):
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        "==================================================",
        "        SMART CLINICAL AI DIAGNOSTIC REPORT       ",
        "==================================================",
        f"Date & Time   : {now}",
        f"Patient Name  : {patient_name} ({patient_gender}, {patient_blood})",
        f"Test Module   : {disease}",
        "--------------------------------------------------",
        "PARAMETERS:"
    ] + [f"- {k}: {v}" for k, v in inputs_dict.items()] + [
        "--------------------------------------------------",
        f"RESULT        : {status}",
        f"RISK SCORE    : {risk_pct:.1f}%",
        f"ADVICE        : {advice}",
        "=================================================="
    ]
    return "\n".join(lines)

# TABS
tab1, tab2, tab3 = st.tabs(["Diagnostic Modules (5 Tests)", "AI Model Analytics", "Patient History Register"])

with tab1:
    selected_disease = st.selectbox("Choose Diagnostic Module:", [
        "1. Diabetes Prediction (Lab Report)",
        "2. Heart Disease Prediction (Lab Report)",
        "3. Breast Cancer Prediction (Biopsy Report)",
        "4. Bone Fracture & Orthopedic Screener",
        "5. General Symptom Checker (No Lab Report)"
    ])

    if selected_disease == "1. Diabetes Prediction (Lab Report)":
        model, acc, rows = load_diabetes_model()
        st.markdown(f'<div class="metric-card"><h3>Diabetes Module | AI Accuracy: {acc}% ({rows} Records)</h3></div>', unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        glucose = col1.number_input("Glucose Level (mg/dL):", 0, 400, 105)
        bmi = col1.number_input("Body Mass Index (BMI):", 0.0, 70.0, float(calc_bmi))
        bp = col2.number_input("Blood Pressure (mm Hg):", 0, 220, 72)
        age = col2.number_input("Age (Years):", 1, 120, 30)

        if st.button("Analyze Diabetes Risk"):
            if glucose >= 250 or bp >= 180:
                st.markdown('<div class="emergency-banner">CRITICAL ALERT: Dangerously high Glucose/BP detected!</div>', unsafe_allow_html=True)
            risk_pct = model.predict_proba([[glucose, bp, bmi, age]])[0][1] * 100
            st.progress(int(risk_pct))
            if risk_pct >= 50:
                status, box, advice = "HIGH RISK (Positive)", "danger-box", "High blood sugar risk detected. Consult an endocrinologist."
            else:
                status, box, advice = "LOW RISK (Normal)", "safe-box", "Parameters are within healthy limits. Maintain a balanced diet."
            st.markdown(f'<div class="{box}"><h4>{status} - Risk: {risk_pct:.1f}%</h4><p>{advice}</p></div>', unsafe_allow_html=True)
            st.session_state.history.append({"Time": datetime.datetime.now().strftime("%H:%M"), "Patient": patient_name, "Module": "Diabetes", "Result": status, "Risk": f"{risk_pct:.1f}%"})
            st.bar_chart(pd.DataFrame({"Patient": [glucose, bp, bmi], "Normal": [100, 75, 22.0]}, index=["Glucose", "BP", "BMI"]))
            st.download_button("Download Report (.txt)", create_report("Diabetes", {"Glucose": glucose, "BP": bp, "BMI": bmi, "Age": age}, status, risk_pct, advice), f"{patient_name}_Diabetes.txt")

    elif selected_disease == "2. Heart Disease Prediction (Lab Report)":
        model, acc, rows = load_heart_model()
        st.markdown(f'<div class="metric-card"><h3>Heart Disease Module | AI Accuracy: {acc}% ({rows} Records)</h3></div>', unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        age = col1.number_input("Age (Years):", 1, 120, 35)
        cp = col1.selectbox("Chest Pain Type (0=Typical, 1=Atypical, 2=Non-anginal, 3=Asymptomatic):", [0, 1, 2, 3], index=2)
        bp = col1.number_input("Resting Blood Pressure (mm Hg):", 50, 250, 118)
        chol = col2.number_input("Serum Cholesterol (mg/dL):", 100, 600, 185)
        thalach = col2.number_input("Maximum Heart Rate Achieved:", 50, 250, 165)
        oldpeak = col2.number_input("ST Depression (Oldpeak):", 0.0, 10.0, 0.2)

        if st.button("Analyze Heart Disease Risk"):
            if bp >= 180 or chol >= 350:
                st.markdown('<div class="emergency-banner">CRITICAL ALERT: Severe Hypertension / Cholesterol detected!</div>', unsafe_allow_html=True)
            risk_pct = model.predict_proba([[age, cp, bp, chol, thalach, oldpeak]])[0][0] * 100
            st.progress(int(risk_pct))
            if risk_pct >= 50:
                status, box, advice = "HIGH RISK (Cardiac Alert)", "danger-box", "Cardiovascular risk indicators elevated. Consult a cardiologist."
            else:
                status, box, advice = "LOW RISK (Normal)", "safe-box", "Cardiovascular parameters appear normal."
            st.markdown(f'<div class="{box}"><h4>{status} - Risk: {risk_pct:.1f}%</h4><p>{advice}</p></div>', unsafe_allow_html=True)
            st.session_state.history.append({"Time": datetime.datetime.now().strftime("%H:%M"), "Patient": patient_name, "Module": "Heart", "Result": status, "Risk": f"{risk_pct:.1f}%"})
            st.bar_chart(pd.DataFrame({"Patient": [bp, chol, thalach], "Normal": [120, 180, 165]}, index=["BP", "Cholesterol", "Max HR"]))
            st.download_button("Download Report (.txt)", create_report("Heart Disease", {"Age": age, "CP": cp, "BP": bp, "Chol": chol, "MaxHR": thalach, "Oldpeak": oldpeak}, status, risk_pct, advice), f"{patient_name}_Heart.txt")

    elif selected_disease == "3. Breast Cancer Prediction (Biopsy Report)":
        model, acc, rows = load_cancer_model()
        st.markdown(f'<div class="metric-card"><h3>Breast Cancer Module | AI Accuracy: {acc}% ({rows} Records)</h3></div>', unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        radius = col1.number_input("Mean Radius:", 0.0, 50.0, 12.0)
        texture = col1.number_input("Mean Texture:", 0.0, 50.0, 15.0)
        perimeter = col2.number_input("Mean Perimeter:", 0.0, 250.0, 78.0)
        area = col2.number_input("Mean Area:", 0.0, 2500.0, 450.0)

        if st.button("Analyze Biopsy Report"):
            risk_pct = model.predict_proba([[radius, texture, perimeter, area]])[0][0] * 100
            st.progress(int(risk_pct))
            if risk_pct >= 50:
                status, box, advice = "HIGH RISK (Malignant)", "danger-box", "Biopsy measurements indicate malignancy. Immediate oncology consultation advised."
            else:
                status, box, advice = "LOW RISK (Benign / Safe)", "safe-box", "Cell measurements fall within benign parameters."
            st.markdown(f'<div class="{box}"><h4>{status} - Risk: {risk_pct:.1f}%</h4><p>{advice}</p></div>', unsafe_allow_html=True)
            st.session_state.history.append({"Time": datetime.datetime.now().strftime("%H:%M"), "Patient": patient_name, "Module": "Oncology", "Result": status, "Risk": f"{risk_pct:.1f}%"})
            st.bar_chart(pd.DataFrame({"Patient": [radius, texture, perimeter], "Benign": [12.0, 16.0, 78.0]}, index=["Radius", "Texture", "Perimeter"]))
            st.download_button("Download Report (.txt)", create_report("Breast Cancer", {"Radius": radius, "Texture": texture, "Perimeter": perimeter, "Area": area}, status, risk_pct, advice), f"{patient_name}_Oncology.txt")

    elif selected_disease == "4. Bone Fracture & Orthopedic Screener":
        st.markdown('<div class="metric-card"><h3>Advanced Orthopedic Bone Fracture & Density Screener</h3></div>', unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            bone_part = st.selectbox("Affected Bone / Body Area:", ["Wrist / Forearm", "Ankle / Foot", "Hip / Femur", "Shoulder / Collarbone", "Spine / Back", "Ribs / Chest"])
            bone_age = st.number_input("Patient Age (Years):", 1, 120, 40)
            pain_level = st.slider("Pain Intensity (1 = Mild, 10 = Unbearable):", 1, 10, 3)
            bmd_tscore = st.number_input("Bone Density T-Score (-4.0 to +2.0):", -4.0, 2.0, -0.5)
            vit_d = st.number_input("Vitamin D Level (ng/mL) [Normal: 30-100]:", 5.0, 150.0, 35.0)
        with col2:
            st.markdown("**Clinical Fracture & Trauma Signs:**")
            trauma = st.checkbox("Recent Fall, Accident, or Direct Impact")
            swelling = st.checkbox("Rapid Swelling, Bruising, or Tenderness")
            deformity = st.checkbox("Visible Bone Deformity or Cracking Sound (Crepitus)")
            cant_bear = st.checkbox("Inability to Move Joint or Bear Weight")
            numbness = st.checkbox("Numbness or Tingling Below Injury Site")

        if st.button("Assess Fracture & Bone Condition"):
            acute_signs = sum([trauma, swelling, deformity, cant_bear, numbness])
            if deformity or numbness or (acute_signs >= 3 and pain_level >= 7):
                st.markdown(f'<div class="emergency-banner">ORTHOPEDIC EMERGENCY ({bone_part}): High probability of Displaced/Complicated Fracture!</div>', unsafe_allow_html=True)
                status, risk_pct, box = f"SEVERE / ACUTE FRACTURE ({bone_part})", 92.0, "danger-box"
                advice = f"Immobilize the {bone_part} with a splint immediately, apply ice pack, and rush to Orthopedic ER for X-Ray/CT Scan."
            elif acute_signs >= 2 or (trauma and pain_level >= 6):
                status, risk_pct, box = f"HAIRLINE / STRESS FRACTURE SUSPECTED ({bone_part})", 72.0, "warn-box"
                advice = f"Possible hairline or non-displaced fracture in {bone_part}. Avoid putting weight/stress and get an X-Ray."
            elif bmd_tscore <= -2.5 or vit_d < 20.0 or (bone_age >= 60 and bmd_tscore <= -1.5):
                status, risk_pct, box = "OSTEOPOROSIS / HIGH FRAGILITY RISK", 65.0, "warn-box"
                advice = "Low Bone Density / Vitamin D deficiency detected. High risk of future fractures; consult an orthopedic doctor for supplements."
            else:
                status, risk_pct, box = "LOW RISK (Healthy Bone Status)", 12.0, "safe-box"
                advice = "No acute fracture indicators and bone health parameters are within safe limits."

            st.progress(int(risk_pct))
            st.markdown(f'<div class="{box}"><h4>{status} - Risk: {risk_pct:.0f}%</h4><p>{advice}</p></div>', unsafe_allow_html=True)
            st.session_state.history.append({"Time": datetime.datetime.now().strftime("%H:%M"), "Patient": patient_name, "Module": f"Bone ({bone_part})", "Result": status, "Risk": f"{risk_pct:.0f}%"})
            st.bar_chart(pd.DataFrame({"Patient": [pain_level * 10, vit_d], "Normal Reference": [10, 45.0]}, index=["Pain Index", "Vitamin D (ng/mL)"]))
            st.download_button("Download Orthopedic Report (.txt)", create_report("Bone Fracture & Orthopedic", {"Body Part": bone_part, "Pain Level": f"{pain_level}/10", "T-Score": bmd_tscore, "Vitamin D": vit_d, "Trauma Signs": acute_signs}, status, risk_pct, advice), f"{patient_name}_Orthopedic.txt")

    elif selected_disease == "5. General Symptom Checker (No Lab Report)":
        st.markdown('<div class="metric-card"><h3>General Symptom Screener (No Lab Report Needed)</h3></div>', unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        s_thirst = col1.checkbox("Excessive Thirst & Frequent Urination")
        s_weight = col1.checkbox("Unexplained Sudden Weight Loss")
        s_fatigue = col1.checkbox("Extreme Fatigue / Blurred Vision")
        s_chest = col2.checkbox("Chest Pain, Tightness, or Pressure")
        s_breath = col2.checkbox("Shortness of Breath During Light Activity")
        s_dizzy = col2.checkbox("Dizziness or Irregular Heartbeat")

        if st.button("Evaluate Physical Symptoms"):
            d_score = sum([s_thirst, s_weight, s_fatigue])
            h_score = sum([s_chest, s_breath, s_dizzy])
            if h_score >= 2:
                status, risk_pct, box, advice = "URGENT CARDIAC SCREENING ADVISED", 85.0, "danger-box", "Multiple heart symptoms detected. Recommend immediate ECG and BP checkup."
            elif d_score >= 2:
                status, risk_pct, box, advice = "DIABETES LAB TEST RECOMMENDED", 75.0, "warn-box", "Signs of high blood sugar detected. Get a Fasting Blood Glucose test."
            elif (d_score + h_score) == 1:
                status, risk_pct, box, advice = "MILD SYMPTOMS", 35.0, "warn-box", "Single mild symptom noted. Rest well and monitor."
            else:
                status, risk_pct, box, advice = "NO MAJOR SYMPTOMS", 10.0, "safe-box", "No critical physical symptoms reported."
            st.markdown(f'<div class="{box}"><h4>{status}</h4><p>{advice}</p></div>', unsafe_allow_html=True)
            st.session_state.history.append({"Time": datetime.datetime.now().strftime("%H:%M"), "Patient": patient_name, "Module": "Symptoms", "Result": status, "Risk": f"{risk_pct:.0f}%"})

with tab2:
    st.subheader("Machine Learning Models Performance")
    _, d_acc, d_rows = load_diabetes_model()
    _, h_acc, h_rows = load_heart_model()
    _, c_acc, c_rows = load_cancer_model()
    perf_df = pd.DataFrame({
        "Model": ["Diabetes", "Heart Disease", "Breast Cancer"],
        "Algorithm": ["Random Forest", "Random Forest", "Random Forest"],
        "Records": [d_rows, h_rows, c_rows],
        "Accuracy (%)": [d_acc, h_acc, c_acc]
    })
    st.table(perf_df)
    st.bar_chart(perf_df.set_index("Model")["Accuracy (%)"])

with tab3:
    st.subheader("Session Patient History Log")
    if len(st.session_state.history) > 0:
        hist_df = pd.DataFrame(st.session_state.history)
        st.dataframe(hist_df, use_container_width=True)
        st.download_button("Export Patient Log (CSV)", hist_df.to_csv(index=False).encode('utf-8'), "Patient_Log.csv", "text/csv")
    else:
        st.info("No patients tested in this session yet.")
