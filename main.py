import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go

# -------------------------------------------------------------
# 1. PAGE CONFIG
# -------------------------------------------------------------
st.set_page_config(page_title="🧠 Mental Health Risk Predictor", layout="wide")

# -------------------------------------------------------------
# 2. LOAD MODEL AND FEATURES
# -------------------------------------------------------------
@st.cache_resource
def load_resources():
    model = joblib.load("mental_health_model (1).pkl")
    feature_names = joblib.load("feature_names.pkl")
    return model, feature_names

model, feature_names = load_resources()

st.title("🧠 Mental Health Risk Prediction System")
st.markdown("Predict your likelihood of needing mental-health support based on workplace & personal factors.")

# -------------------------------------------------------------
# 3. USER INPUT FORM
# -------------------------------------------------------------
with st.form("user_input"):
    st.subheader("👤 Personal Details")
    c1, c2 = st.columns(2)
    with c1:
        age = st.number_input("Age", 18, 65, 25)
        gender = st.selectbox("Gender", ["Male", "Female", "Other"])
        family_history = st.selectbox("Family history of mental illness?", ["Yes", "No"])
    with c2:
        work_interfere = st.selectbox("Work interferes with mental health?", ["Never", "Rarely", "Sometimes", "Often"])
        remote_work = st.selectbox("Do you work remotely?", ["Yes", "No"])
        benefits = st.selectbox("Does employer provide mental-health benefits?", ["Yes", "No"])

    st.subheader("💼 Workplace Factors")
    c3, c4 = st.columns(2)
    with c3:
        anonymity = st.selectbox("Anonymity protected when seeking help?", ["Yes", "No"])
        care_options = st.selectbox("Employer provides care options?", ["Yes", "No"])
    with c4:
        wellness_program = st.selectbox("Company wellness program?", ["Yes", "No"])
        supervisor_support = st.selectbox("Can talk to supervisor about mental health?", ["Yes", "No"])

    st.subheader("💬 Attitude & Awareness")
    mental_health_consequence = st.selectbox("Negative consequences for discussing mental health?", ["Yes", "No", "Maybe"])
    phys_health_consequence = st.selectbox("Negative consequences for physical health issues?", ["Yes", "No", "Maybe"])

    st.subheader("🧩 Company Environment")
    coworkers = st.selectbox("Can talk to coworkers about mental health?", ["Yes", "No"])
    leave = st.selectbox("Ease of taking medical leave?", ["Yes", "No", "Somewhat"])
    tech_company = st.selectbox("Work in a tech company?", ["Yes", "No"])

    submit = st.form_submit_button("🔍 Predict My Risk")

# -------------------------------------------------------------
# 4. PREDICT AFTER SUBMIT
# -------------------------------------------------------------
if submit:
    # Prepare input
    input_data = pd.DataFrame({
        "Age": [age],
        "Gender": [0 if gender == "Male" else 1],
        "family_history": [1 if family_history == "Yes" else 0],
        "work_interfere": [["Never", "Rarely", "Sometimes", "Often"].index(work_interfere)],
        "remote_work": [1 if remote_work == "Yes" else 0],
        "benefits": [1 if benefits == "Yes" else 0],
        "anonymity": [1 if anonymity == "Yes" else 0],
        "care_options": [1 if care_options == "Yes" else 0],
        "wellness_program": [1 if wellness_program == "Yes" else 0],
        "supervisor_support": [1 if supervisor_support == "Yes" else 0],
        "mental_health_consequence": [["No", "Maybe", "Yes"].index(mental_health_consequence)],
        "phys_health_consequence": [["No", "Maybe", "Yes"].index(phys_health_consequence)],
        "coworkers": [1 if coworkers == "Yes" else 0],
        "leave": [["No", "Somewhat", "Yes"].index(leave)],
        "tech_company": [1 if tech_company == "Yes" else 0]
    })

    # Match model features
    for col in feature_names:
        if col not in input_data.columns:
            input_data[col] = 0
    input_data = input_data[feature_names]

    # Make predictions
    prediction = model.predict(input_data)[0]
    proba = model.predict_proba(input_data)[0]

    st.markdown("---")
    st.subheader("🔎 Prediction Result")

    if prediction == 1:
        st.error(f"⚠️ **High risk of needing mental-health treatment.**")
        st.write(f"**Confidence:** {proba[1]*100:.2f}%")
        st.markdown("""
        ### 💡 Suggestions
        - Talk to a counselor or therapist.  
        - Maintain work-life balance and regular exercise.  
        - Take short breaks and stay connected socially.  
        """)
    else:
        st.success(f"✅ **Low risk detected.**")
        st.write(f"**Confidence:** {proba[0]*100:.2f}%")
        st.markdown("""
        ### 🌿 Keep It Up
        - Keep up self-care routines.  
        - Support peers at work.  
        - Stay aware of your mental health.  
        """)

    # -------------------------------------------------------------
    # 5. GRAPHS (INSIDE submit)
    # -------------------------------------------------------------
    st.subheader("📊 Prediction Confidence")
    fig, ax = plt.subplots()
    ax.pie(
        [proba[0], proba[1]],
        labels=["Low Risk", "High Risk"],
        autopct="%1.1f%%",
        startangle=90,
        shadow=True
    )
    ax.axis("equal")
    st.pyplot(fig)

    st.subheader("🔥 Top 10 Most Influential Factors")
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    top_features = [feature_names[i] for i in indices[:10]]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(top_features[::-1], importances[indices[:10]][::-1])
    ax.set_xlabel("Importance Score")
    ax.set_ylabel("Features")
    ax.set_title("Top 10 Features Influencing Predictions")
    st.pyplot(fig)

    st.subheader("🧩 Your Mental Health Profile Snapshot")
    norm_values = (input_data.iloc[0] - input_data.min()) / (input_data.max() - input_data.min())

    fig = go.Figure(data=go.Scatterpolar(
        r=norm_values.values,
        theta=norm_values.index,
        fill='toself',
        name='Your Profile'
    ))

    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        showlegend=False,
        width=700,
        height=500
    )

    st.plotly_chart(fig)

# -------------------------------------------------------------
# 6. FOOTER
# -------------------------------------------------------------
st.markdown("---")
st.caption("Developed with 💙 using Streamlit | Model : RandomForestClassifier")
