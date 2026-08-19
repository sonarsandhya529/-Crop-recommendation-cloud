# Cloud-Based Crop Yield Prediction Project Report

## 1. Project Overview
This project uses Machine Learning and Cloud Computing to predict crop suitability based on environmental parameters like Nitrogen (N), Phosphorus (P), Potassium (K), Temperature, Humidity, Soil pH, and Rainfall.

## 2. System Architecture
- **Frontend:** Streamlit (Python Web Framework)
- **Backend:** Scikit-Learn (Random Forest Classifier)
- **Cloud Deployment:** Streamlit Community Cloud / Render

## 3. Project Implementation (Python Code)

```python
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import pickle

# Load or Mock Dataset for Training
@st.cache_resource
def train_model():
    # Example training structure
    data = {
        'N': [90, 85, 60, 74, 78],
        'P': [42, 58, 55, 35, 42],
        'K': [43, 41, 44, 40, 42],
        'temperature': [20.8, 21.7, 23.0, 26.4, 20.1],
        'humidity': [82.0, 80.3, 82.3, 80.1, 81.6],
        'ph': [6.5, 7.0, 7.8, 6.9, 7.5],
        'rainfall': [202.9, 226.6, 263.9, 242.6, 262.7],
        'label': ['rice', 'rice', 'rice', 'rice', 'rice']
    }
    df = pd.DataFrame(data)
    X = df.drop('label', axis=1)
    y = df['label']
    model = RandomForestClassifier()
    model.fit(X, y)
    return model

model = train_model()

st.title("🌾 Crop Yield & Suitability Predictor")
st.write("Enter soil and weather parameters to predict the best crop.")

n = st.number_input("Nitrogen (N)", min_value=0, max_value=150, value=90)
p = st.number_input("Phosphorus (P)", min_value=0, max_value=150, value=42)
k = st.number_input("Potassium (K)", min_value=0, max_value=150, value=43)
temp = st.number_input("Temperature (°C)", min_value=0.0, max_value=50.0, value=25.0)
humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=80.0)
ph = st.number_input("Soil pH", min_value=0.0, max_value=14.0, value=6.5)
rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=500.0, value=200.0)

if st.button("Predict Best Crop"):
    features = np.array([[n, p, k, temp, humidity, ph, rainfall]])
    prediction = model.predict(features)
    st.success(f"🎉 The recommended crop for your soil is: **{prediction[0].upper()}**")
```

## 4. Deployment Steps
1. Create a GitHub repository and upload `app.py` and `requirements.txt`.
2. Link Github to Streamlit Community Cloud.
3. Click 'Deploy'. Your cloud project is live!
