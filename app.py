import streamlit as st
import joblib
import numpy as np

# Load trained model
model = joblib.load("student_model.pkl")

st.title("🎓 Student Performance Prediction")

st.write("Enter student details below:")

# Input fields
study_hours = st.number_input("Study Hours", min_value=0, max_value=24, value=5)
attendance = st.number_input("Attendance (%)", min_value=0, max_value=100, value=75)
previous_marks = st.number_input("Previous Marks", min_value=0, max_value=100, value=60)

if st.button("Predict Result"):
    input_data = np.array([[study_hours, attendance, previous_marks]])
    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.success("Prediction: Pass ✅")
    else:
        st.error("Prediction: Fail ❌")
st.subheader("📊 Data Analysis")

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load same training dataset
data = pd.read_csv("student_data.csv")

# Pass vs Fail count
st.write("Pass vs Fail Distribution")
fig1, ax1 = plt.subplots()
sns.countplot(x="result", data=data, ax=ax1)
st.pyplot(fig1)

# Study hours vs result
st.write("Study Hours vs Result")
fig2, ax2 = plt.subplots()
sns.boxplot(x="result", y="study_hours", data=data, ax=ax2)
st.pyplot(fig2)

# Attendance vs marks
st.write("Attendance vs Marks")
fig3, ax3 = plt.subplots()
sns.scatterplot(x="attendance", y="previous_marks", hue="result", data=data, ax=ax3)
st.pyplot(fig3)
st.subheader("🧠 Model Decision Explanation")

importance = pd.read_csv("importance.csv")

fig4, ax4 = plt.subplots()
sns.barplot(x="Importance", y="Feature", data=importance, ax=ax4)
st.pyplot(fig4)
