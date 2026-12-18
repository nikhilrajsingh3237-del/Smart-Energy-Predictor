import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Smart Energy Predictor",
    page_icon="⚡",
    layout="wide"
)

model = joblib.load("electricity_model (1).pkl")

st.markdown("""
<style>
.stApp {
    background-color: #0b1220;
    color: white;
}
h1, h2, h3 {
    color: #60a5fa;
}
label, [data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p {
    color: white !important;
}
.stButton button {
    background-color: #2563eb;
    color: white !important;
    border: none;
    font-weight: 600;
}
.stButton button p {
    color: white !important;
}
.stButton button:hover {
    background-color: #1d4ed8;
    color: white !important;
}
[data-testid="stMetric"] {
    background: #17243a;
    padding: 20px;
    border-radius: 12px;
}
[data-testid="stMetricValue"],
[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] p {
    color: white !important;
}
</style>
""", unsafe_allow_html=True)

st.title("⚡ Smart Energy Predictor")
st.subheader("Electricity Consumption Prediction Using Machine Learning")

st.write(
    "Predict electricity consumption using "
    "temperature, humidity and working-day information."
)

st.divider()

st.header("Enter Your Parameters")

col1, col2 = st.columns(2)

with col1:
    temperature = st.slider(
        "Temperature (°C)", 0, 50, 35
    )
    humidity = st.slider(
        "Humidity (%)", 0, 100, 60
    )

with col2:
    day = st.number_input(
        "Day of Year", 1, 365, 100
    )
    working_day = st.selectbox(
        "Working Day", ["Yes", "No"]
    )

if st.button("⚡ Predict Electricity", use_container_width=True):

    input_data = pd.DataFrame({
        "Day": [day],
        "Temperature": [temperature],
        "Humidity": [humidity],
        "Working_Day": [1 if working_day == "Yes" else 0]
    })

    prediction = model.predict(input_data)[0]

    st.success("Prediction Completed Successfully!")

    st.metric(
        "Predicted Electricity Consumption",
        f"{prediction:.2f} Units"
    )

    st.write("### Input Summary")
    st.write(f"Temperature: {temperature} °C")
    st.write(f"Humidity: {humidity}%")
    st.write(f"Working Day: {working_day}")

st.divider()

st.header("About This Project")

st.write("""
This project uses a Linear Regression Machine Learning model
to estimate electricity consumption.

Technologies:
- Python
- Pandas
- Scikit-learn
- Streamlit
- Google Colab
""")

st.info(
    "Note: This prototype uses a synthetic sample dataset. "
    "Predictions are for educational demonstration, not actual "
    "electricity billing or grid forecasting."
)

st.caption("Developed as an Electrical Engineering Machine Learning Project.")
