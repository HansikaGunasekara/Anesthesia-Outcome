import streamlit as st
import pandas as pd
import pickle

# -------------------------------
# Load the trained model
# -------------------------------
with open("anesthesia_outcome_model.pkl", "rb") as f:
    model = pickle.load(f)
st.set_page_config(page_title="Personalized Anaesthesia Management", page_icon="🩺", layout="wide")
st.title("🩺 Personalized Anesthesia Outcome Predictor")

st.markdown("""
This app predicts the **Outcome** for a patient based on peri-operative data.  
Please fill in the patient details below and click **Predict Outcome**.
""")

# -------------------------------
# Input form
# -------------------------------
with st.form("prediction_form"):
    st.subheader("Enter Patient Details")

    # Numeric inputs
    age = st.number_input("Age", min_value=0, max_value=120, value=45)
    bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=25.0)
    surgery_duration = st.number_input("Surgery Duration (mins)", min_value=0, max_value=1000, value=120)
    pain_level = st.slider("Pain Level (1–10)", min_value=1, max_value=10, value=5)

    # Categorical inputs
    gender = st.selectbox("Gender", ["Male", "Female"])
    surgery_type = st.selectbox("Surgery Type", ['Neurological', 'Cardiovascular', 'Orthopedic', 'Cosmetic'])
    anesthesia_type = st.selectbox("Anesthesia Type", ["General", "Local"])
    complications = st.selectbox("Complications", ['None', 'Nausea, mild bleeding', 'Delayed recovery', 'Respiratory distress'])

    # 🔹 Use the actual unique dataset values
    preoperative_notes = st.selectbox(
        "Preoperative Notes",
        ["Hypertension, diabetes", "Stable, no allergies"]
    )
    postoperative_notes = st.selectbox(
        "Postoperative Notes",
        ["Minimal pain, no complications", "Pain, slow recovery"]
    )

    submitted = st.form_submit_button("Predict Outcome")

# -------------------------------
# Make prediction
# -------------------------------
if submitted:
    input_data = pd.DataFrame({
        'Age': [age],
        'Gender': [gender],
        'BMI': [bmi],
        'SurgeryType': [surgery_type],
        'SurgeryDurationMinutes': [surgery_duration],
        'AnesthesiaType': [anesthesia_type],
        'PainLevel': [pain_level],
        'Complications': [complications],
        'PreoperativeNotes': [preoperative_notes],
        'PostoperativeNotes': [postoperative_notes]
    })

    prediction = model.predict(input_data)
    probability = model.predict_proba(input_data)[0][1]

    st.subheader("Prediction Results")
    st.write(f"**Predicted Outcome:** {prediction[0]}")
    st.write(f"**Risk of adverse outcome:** {probability:.2f}")

    if probability > 0.7:
        st.warning("⚠️ High likelihood of adverse outcome. Consider detailed monitoring.")
    else:
        st.success("✅ Low predicted risk of adverse outcome.")
