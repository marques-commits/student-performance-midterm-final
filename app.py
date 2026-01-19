from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load all saved files
model = joblib.load('student_model.pkl')
scaler = joblib.load('scaler.pkl')
le_race = joblib.load('le_race.pkl')
le_gender = joblib.load('le_gender.pkl')
le_parental = joblib.load('le_parental.pkl')
le_lunch = joblib.load('le_lunch.pkl')
le_test_prep = joblib.load('le_test_prep.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Get user inputs from form
    gender = request.form['gender']
    parental_edu = request.form['parental_edu']
    lunch = request.form['lunch']
    test_prep = request.form['test_prep']
    math = float(request.form['math'])
    reading = float(request.form['reading'])
    writing = float(request.form['writing'])

    # Encode them using the same encoders from training
    gender_enc = le_gender.transform([gender])[0]
    parental_enc = le_parental.transform([parental_edu])[0]
    lunch_enc = le_lunch.transform([lunch])[0]
    test_prep_enc = le_test_prep.transform([test_prep])[0]

    # Scale scores
    scores_scaled = scaler.transform([[math, reading, writing]])

    # Create feature array (same order as training data)
    features = np.array([[
        gender_enc,
        parental_enc,
        lunch_enc,
        test_prep_enc,
        scores_scaled[0][0],
        scores_scaled[0][1],
        scores_scaled[0][2]
    ]])

    # Predict
    pred_enc = model.predict(features)[0]
    prediction = le_race.inverse_transform([pred_enc])[0]

    # Disclaimer
    disclaimer = "Important Note: The dataset uses anonymous group codes (A–E) for privacy reasons. These do NOT correspond to specific ethnicities such as Black, White, Latino, Asian, etc. The prediction is based only on the provided data patterns."

    return render_template('index.html', prediction=prediction, disclaimer=disclaimer)

if __name__ == '__main__':
    app.run(debug=True)