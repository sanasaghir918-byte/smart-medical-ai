import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_breast_cancer

# Page Configuration
st.set_page_config(page_title="Multi-Disease AI System", layout="centered")

# ==========================================
# CUSTOM CSS STYLING (Frontend Design)
# ==========================================
st.markdown("""
<style>
    /* Main Background & Font */
    .stApp {
        background-color: #f4f7fb;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    
    /* Custom HTML Header Banner */
    .header-box {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        padding: 25px;
        border-radius: 15px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
        margin-bottom: 25px;
    }
    .header-box h1 {
        margin: 0;
        font-size: 28px;
        font-weight: 700;
        color: #ffffff;
    }
    .header-box p {
        margin: 8px 0 0 0;
        font-size: 15px;
        color: #dce6f7;
    }

    /* Info Card Styling */
    .info-card {
        background-color: #ffffff;
        padding: 15px 20px;
        border-left: 5px solid #2a5298;
        border-radius: 8px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05);
        margin-bottom: 20px;
        color: #333333;
    }

    /* Custom Predict Button */
    div.stButton > button {
        background: linear-gradient(90deg, #1e3c72 0%, #2a5298 100%);
        color: white;
        border: none;
        padding: 10px 25px;
        font-size: 16px;
        font-weight: bold;
        border-radius: 8px;
        width: 100%;
        transition: 0.3s;
    }
    div.stButton > button:hover {
        background: linear-gradient(90deg, #2a5298 0%, #1e3c72 100%);
        box-shadow: 0 4px 12px rgba(42, 82, 152, 0.4);
    }

    /* Result Alert Boxes */
    .result-danger {
        background-color: #ffe6e6;
        border-left: 6px solid #ff3333;
        color: #990000;
        padding: 18px;
        border-radius: 10px;
        font-size: 17px;
        font-weight: 600;
        margin-top: 20px;
    }
    .result-safe {
        background-color: #e6ffed;
        border-left: 6px solid #28a745;
        color: #155724;
        padding: 18px;
        border-radius: 10px;
        font-size: 17px;
        font-weight: 600;
        margin-top: 20px;
    }

    /* Footer */
    .footer {
        text-align: center;
        color: #777777;
        font-size: 13px;
        margin-top: 40px;
        padding-top: 10px;
        border-top: 1px solid #dddddd;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# CUSTOM HTML HEADER
# ==========================================
st.markdown("""
<div class="header-box">
    <h1>AI-Based Multi-Disease Detection System</h1>
    <p>Powered by Python, Machine Learning (Random Forest), HTML & CSS</p>
</div>
""", unsafe_allow_html=True)

# Sidebar Navigation Menu
st.sidebar.title("Navigation Menu")
selected_disease = st.sidebar.selectbox(
    "Choose a Disease to Predict:",
    ["Diabetes Prediction", "Heart Disease Prediction", "Breast Cancer Prediction"]
)

# ==========================================
# MACHINE LEARNING MODELS (AI Backend)
# ==========================================
@st.cache_resource
def load_diabetes_model():
    url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
    cols = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DPF', 'Age', 'Outcome']
    df = pd.read_csv(url, names=cols)
    X = df[['Glucose', 'BloodPressure', 'BMI', 'Age']]
    y = df['Outcome']
    model = RandomForestClassifier(random_state=42)
    model.fit(X, y)
    return model

@st.cache_resource
def load_heart_model():
    url = "https://raw.githubusercontent.com/sharmaroshan/Heart-UCI-Dataset/master/heart.csv"
    df = pd.read_csv(url)
    X = df[['age', 'cp', 'trestbps', 'chol', 'thalach', 'oldpeak']]
    y = df['target']
    model = RandomForestClassifier(random_state=42)
    model.fit(X, y)
    return model

@st.cache_resource
def load_cancer_model():
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    X = df[['mean radius', 'mean texture', 'mean perimeter', 'mean area']]
    y = data.target
    model = RandomForestClassifier(random_state=42)
    model.fit(X, y)
    return model

# ==========================================
# 1. DIABETES PAGE
# ==========================================
if selected_disease == "Diabetes Prediction":
    st.markdown("""
    <div class="info-card">
        <h3>Diabetes Risk Assessment</h3>
        <p>Enter the patient's blood test parameters below to analyze diabetes risk.</p>
    </div>
    """, unsafe_allow_html=True)
    
    model = load_diabetes_model()
    
    glucose = st.number_input("Glucose Level (mg/dL):", 0, 300, 100)
    bp = st.number_input("Blood Pressure (mm Hg):", 0, 200, 72)
    bmi = st.number_input("Body Mass Index (BMI):", 0.0, 70.0, 23.0)
    age = st.number_input("Age (Years):", 1, 120, 30)
    
    if st.button("Predict Diabetes"):
        res = model.predict([[glucose, bp, bmi, age]])
        if res[0] == 1:
            st.markdown('<div class="result-danger">High Risk: Positive for Diabetes. Please consult a doctor.</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="result-safe">Low Risk: Negative for Diabetes. Report looks normal.</div>', unsafe_allow_html=True)

# ==========================================
# 2. HEART DISEASE PAGE
# ==========================================
elif selected_disease == "Heart Disease Prediction":
    st.markdown("""
    <div class="info-card">
        <h3>Heart Disease Risk Assessment</h3>
        <p>Enter cardiovascular report details below to check heart health.</p>
    </div>
    """, unsafe_allow_html=True)
    
    model = load_heart_model()
    
    age = st.number_input("Age (Years):", 1, 120, 35)
    cp = st.selectbox("Chest Pain Type (0 = Typical Angina, 1 = Atypical, 2 = Non-anginal, 3 = Asymptomatic):", [0, 1, 2, 3])
    bp = st.number_input("Resting Blood Pressure (mm Hg):", 50, 250, 118)
    chol = st.number_input("Serum Cholesterol (mg/dL):", 100, 600, 185)
    thalach = st.number_input("Maximum Heart Rate Achieved:", 50, 250, 165)
    oldpeak = st.number_input("ST Depression (Oldpeak):", 0.0, 10.0, 0.2)
    
    if st.button("Predict Heart Disease"):
        res = model.predict([[age, cp, bp, chol, thalach, oldpeak]])
        if res[0] == 0:
            st.markdown('<div class="result-danger">High Risk: Signs of Heart Disease detected. Please consult a cardiologist.</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="result-safe">Low Risk: Heart parameters look normal.</div>', unsafe_allow_html=True)

# ==========================================
# 3. BREAST CANCER PAGE
# ==========================================
elif selected_disease == "Breast Cancer Prediction":
    st.markdown("""
    <div class="info-card">
        <h3>Breast Cancer Risk Assessment</h3>
        <p>Enter cell nuclei measurements from biopsy report below.</p>
    </div>
    """, unsafe_allow_html=True)
    
    model = load_cancer_model()
    
    radius = st.number_input("Mean Radius:", 0.0, 50.0, 12.0)
    texture = st.number_input("Mean Texture:", 0.0, 50.0, 15.0)
    perimeter = st.number_input("Mean Perimeter:", 0.0, 250.0, 78.0)
    area = st.number_input("Mean Area:", 0.0, 2500.0, 450.0)
    
    if st.button("Predict Breast Cancer"):
        res = model.predict([[radius, texture, perimeter, area]])
        if res[0] == 0:
            st.markdown('<div class="result-danger">High Risk: Malignant Tumor detected (Positive). Immediate medical consultation advised.</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="result-safe">Low Risk: Benign (Non-cancerous / Safe).</div>', unsafe_allow_html=True)

# ==========================================
# CUSTOM HTML FOOTER
# ==========================================
st.markdown("""
<div class="footer">
    Developed using Python, Scikit-Learn, Streamlit, HTML5 & CSS3 | Academic AI Project
</div>
""", unsafe_allow_html=True)