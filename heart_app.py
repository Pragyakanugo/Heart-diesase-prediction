import numpy as np
import pandas as pd 
import matplotlib.pyplot as plt
df = pd.read_csv("Heart_Disease_Prediction.csv")
df.head()
import seaborn as sns
from sklearn.model_selection import train_test_split

X = df.drop('Heart Disease', axis=1)
y = df['Heart Disease']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

from sklearn.neighbors import KNeighborsClassifier   # ← import KNN
model = KNeighborsClassifier(n_neighbors=5)          # ← create model
model.fit(X_train, y_train)                          # ← train model

y_pred = model.predict(X_test)                       # ← test model

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

accuracy = accuracy_score(y_test, y_pred)
print("KNN Model Accuracy:", accuracy)

print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

new_data = [[63,1,3,145,233,1,0,150,0,2.3,0,0,1]]
print(model.predict(new_data))

import streamlit as st
import pickle

st.title("❤️ Heart Disease Prediction App")

Age = st.number_input("Enter Age:")
Sex = st.selectbox("Gender:", ["Male", "Female"])
# aur bhi features add kar...

if st.button("Predict", key="predict_btn"):
    # prediction logic yahan likh

    result = model.predict([[Age, ...]])
    if result[0] == 1:
        st.error("⚠️ High chance of Heart Disease")
    else:
        st.success("✅ Low chance of Heart Disease")

        st.title("❤️ Heart Disease Prediction App")

Age = st.number_input("Enter Age:", min_value=1, max_value=120)
Sex = st.selectbox("Select Gender", ["Male", "Female"])
Chest_pain  = st.selectbox("Chest Pain Type", [0, 1, 2, 3])
BP = st.number_input("Resting Blood Pressure:", min_value=80, max_value=200)
Cholestoral = st.number_input("Serum Cholestoral (mg/dl):", min_value=100, max_value=600)
FBS_over120 = st.selectbox("Fasting Blood Sugar > 120 mg/dl:", [0, 1])
EKG_results = st.selectbox("Resting ECG Results:", [0, 1, 2])
Max_HR = st.number_input("Max Heart Rate Achieved:", min_value=60, max_value=220)
Exercise_angina = st.selectbox("Exercise Induced Angina:", [0, 1])
ST_Depression = st.number_input("ST Depression:", min_value=0.0, max_value=10.0, format="%.1f")
Slope_of_ST = st.selectbox("Slope of Peak Exercise ST:", [0, 1, 2])
Number_of_Major_Vessels_fluro = st.selectbox("Number of Major Vessels (0–3):", [0, 1, 2, 3])
thallium = st.selectbox("Thalassemia:", [0, 1, 2, 3])

if st.button("Predict", key="predict_btn2"):

    # Gender ko numeric me convert karo
    Sex_val = 1 if Sex == "Male" else 0

    # Input features ko ek array me dalo (same order jaisa training me tha)
    input_data = np.array([[Age, Sex_val, Chest_pain, BP, Cholestoral, FBS_over120, EKG_results,
                            Max_HR, Exercise_angina, ST_Depression, Slope_of_ST, Number_of_Major_Vessels_fluro, thallium]])

    result = model.predict(input_data)

    if result[0] == 1:
        st.error("⚠️ High chance of Heart Disease")
    else:
        st.success("✅ Low chance of Heart Disease")





