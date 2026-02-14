# Student Performance Prediction & Analytics (ML Web App)

## Overview
This project predicts whether a student will PASS or FAIL based on academic behavior.
It is an end-to-end machine learning application with training, prediction, visualization, and deployment.

## Features
- Predict student result using ML model
- Interactive web interface (Streamlit)
- Data analysis dashboard
- Feature importance explanation
- Real-time user input prediction

## Tech Stack
Python  
Pandas, NumPy  
Scikit-Learn  
Matplotlib, Seaborn  
Streamlit

## How It Works
1. Train model using historical student data
2. Save trained model (.pkl)
3. User enters details in web app
4. App predicts pass/fail
5. Dashboard shows analytics graphs

## Machine Learning Model
Logistic Regression Classifier

## Project Structure
student-performance-prediction-ml/
│── app.py
│── student_ml.py
│── student_model.pkl
│── student_data.csv
│── importance.csv
│── README.md

## Run Locally
Install libraries:
pip install pandas numpy matplotlib seaborn scikit-learn streamlit joblib

Run application:
streamlit run app.py
## Application Preview

### Prediction Page
![Prediction](screenshots/prediction.png)

### Study Hours vs Result
![Study Hours vs Result](screenshots/study_vs_result.png)

### Attendance vs Previous Marks
![Attendance vs Previous](screenshots/attendance_vs_previous.png)

### Pass vs Fail Distribution
![Pass vs Fail](screenshots/pass_vs_fail.png)

### Model Decision Explanation
![Model Explanation](screenshots/model_explanation.png)

