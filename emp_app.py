import streamlit as st
import pandas as pd
from joblib import load

# ---- load trained model ----
model = load("Logistic_Regression_model.joblib")

# ---- same mappings as training ----
gender_map = {'Female':0,'Male':1,'Other':2,'Missing':3}
rel_exp_map = {'Has relevent experience':0,'Not relevent experience':1,'Missing':2}
edu_level_map = {
    'High School':0,'Graduate':1,'Masters':2,'Phd':3,'Missing':4,'Primary School':5
}
enrolled_map = {
    'no_enrollment':0,'Full time course':1,'Part time course':2,'Missing':3
}

st.title("Employee Retention Prediction")

st.header("Enter Employee Information")

# numeric field
city_development_index = st.number_input(
    "city_development_index (e.g. 0.52)", min_value=0.0, max_value=1.0, step=0.01
)

# categorical inputs (same text as mapping keys)
gender = st.selectbox("Gender", list(gender_map.keys()))
relevent_experience = st.selectbox("Relevant Experience", list(rel_exp_map.keys()))
enrolled_university = st.selectbox("Enrolled University", list(enrolled_map.keys()))
education_level = st.selectbox("Education Level", list(edu_level_map.keys()))

# encoded
experience = st.number_input("Experience (in years)", min_value=0, step=1)
company_size = st.number_input("Company Size", min_value=0, step=1)
company_type = st.number_input("Company Type (encoded number)", min_value=0, step=1)
last_new_job = st.number_input("Last New Job (encoded number)", min_value=0, step=1)

if st.button("Predict"):
    input_df = pd.DataFrame([{
        "city_development_index": city_development_index,
        "gender": gender_map[gender],
        "relevent_experience": rel_exp_map[relevent_experience],
        "enrolled_university": enrolled_map[enrolled_university],
        "education_level": edu_level_map[education_level],
        "experience": experience,
        "company_size": company_size,
        "company_type": company_type,
        "last_new_job": last_new_job
    }])

    pred = model.predict(input_df)[0]

    if pred == 1:
        st.success("EMPLOYEE WILL LOOK FOR A NEW JOB")
    else:
        st.info("EMPLOYEE WILL NOT LOOK FOR NE JOB")
