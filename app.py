import streamlit as st
import pandas as pd
import joblib
st.set_page_config(
    page_title="Wine Quality Prediction",
    page_icon="🍷",
)
@st.cache_resource
def load_model():
    return joblib.load('winequality.pkl')

model=load_model()

st.title("Wine Quality Prediction")

st.text("User Input")

with st.form("inputs"):
    col1, col2 = st.columns(2)
    with col1:
        fixed_acidity=st.number_input("Fixed Acidity",max_value=16)
        volatile_acidity=st.number_input("Volatile Acidity",max_value=2.0)
        chlorides=st.slider("Chlorides",min_value=0.0,max_value=1.0,step=0.001)
        free_sulfur_dioxide=st.number_input("Free Sulfur Dioxide",min_value=0.0,max_value=100.0,step=1.0)
        pH=st.number_input("pH",min_value=2.00,max_value=4.00,step=0.01)
        sulphates=st.number_input("Sulphates",min_value=0.00,max_value=2.00,step=0.01)
    with col2:
        citric_acid=st.number_input("Citric Acid",max_value=1.0)
        residual_sugar=st.number_input("Residual Sugar",max_value=20.0)
        total_sulfur_dioxide=st.number_input("Total Sulfur Dioxide",min_value=0.0,max_value=300.0,step=1.0)
        density=st.slider("Density",min_value=0.99000,max_value=1.00000,step=0.00001)
        alcohol = st.number_input("Alcohol Content", min_value = 8.00, max_value = 15.00, step = 0.01)

    submitted = st.form_submit_button("Predict Quality")

if submitted:
    data = pd.DataFrame({
        'fixed acidity': [fixed_acidity],
        'volatile acidity': [volatile_acidity],
        'chlorides': [chlorides],
        'free sulfur dioxide': [free_sulfur_dioxide],
        'pH': [pH],
        'sulphates': [sulphates],
        'citric acid': [citric_acid],
        'residual sugar': [residual_sugar],
        'total sulfur dioxide': [total_sulfur_dioxide],
        'density': [density],
        'alcohol': [alcohol]
    })
    data = data[model.feature_names_in_]
    prediction = model.predict(data)
    st.subheader("Predicted Wine Quality")
    st.metric("Quality Score", f"{prediction[0]:.2f}")

   