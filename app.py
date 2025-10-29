from flask import Flask, render_template, request
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load model
model = pickle.load(open('model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    study_hours = float(request.form['study_hours'])
    attendance = float(request.form['attendance'])
    parental_education = request.form['parental_education']
    gender = request.form['gender']

    parental_education_levels = ['Bachelor', 'High School', 'Master', 'PhD']
    gender_levels = ['Male', 'Female']

    input_dict = {
        'Study_Hours': study_hours,
        'Attendance': attendance,
        'Parental_Education_Bachelor': 1 if parental_education == 'Bachelor' else 0,
        'Parental_Education_High School': 1 if parental_education == 'High School' else 0,
        'Parental_Education_Master': 1 if parental_education == 'Master' else 0,
        'Parental_Education_PhD': 1 if parental_education == 'PhD' else 0,
        'Gender_Male': 1 if gender == 'Male' else 0
    }

    features = pd.DataFrame([input_dict])
    features = features[['Study_Hours', 'Attendance', 
                         'Parental_Education_Bachelor',
                         'Parental_Education_High School',
                         'Parental_Education_Master',
                         'Parental_Education_PhD',
                         'Gender_Male']]

    prediction = model.predict(features)[0]

    return render_template('index.html', prediction_text=f'🎓 Predicted Exam Score: {prediction:.2f}')

if __name__ == "__main__":
    app.run(debug=True)