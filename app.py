# ===== 5. Streamlit app =====
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Anaemia Classifier", layout="centered")

@st.cache_resource
def load_model():
    return joblib.load("anaemia_model.pkl")

bundle = load_model()
model, FEATURES = bundle["model"], bundle["features"]

st.title("Anaemia Classification")
st.caption(f"Model: **{bundle['name']}**  •  Test accuracy: **{bundle['accuracy']*100:.2f}%**")
st.write("Enter the blood test values from a CBC report to check for anaemia.")

with st.form("input_form"):
    gender = st.radio("Gender", ["Male", "Female"], horizontal=True)
    c1, c2 = st.columns(2)
    hb   = c1.number_input("Hemoglobin (g/dL)", 3.0, 25.0, 13.0, 0.1)
    mch  = c2.number_input("MCH (pg)",          10.0, 45.0, 27.0, 0.1)
    mchc = c1.number_input("MCHC (g/dL)",       20.0, 40.0, 32.0, 0.1)
    mcv  = c2.number_input("MCV (fL)",          50.0, 130.0, 88.0, 0.1)
    submitted = st.form_submit_button("Predict", use_container_width=True)

if submitted:
    x = pd.DataFrame([[1 if gender == "Female" else 0, hb, mch, mchc, mcv]], columns=FEATURES)
    pred = int(model.predict(x)[0])
    prob = float(model.predict_proba(x)[0][1]) if hasattr(model, "predict_proba") else float(pred)
    if pred == 1:
        st.error(f"### Anaemic\nProbability of anaemia: **{prob*100:.1f}%**")
    else:
        st.success(f"### Not Anaemic\nProbability of anaemia: **{prob*100:.1f}%**")
    st.progress(prob)
    with st.expander("Input values"):
        st.dataframe(x.assign(Gender=gender), hide_index=True)

st.divider()
st.caption("Note: Educational project only — not a medical diagnosis. Consult a doctor for medical advice.")