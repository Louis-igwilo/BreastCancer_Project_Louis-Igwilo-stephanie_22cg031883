from flask import Flask, render_template, request
import joblib
import numpy as np
import os

app = Flask(__name__)

# Absolute Path Fix for Render
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Ensure these files exist in your 'model' folder!
model = joblib.load(os.path.join(BASE_DIR, 'model', 'breast_cancer_model.pkl'))
scaler = joblib.load(os.path.join(BASE_DIR, 'model', 'scaler.pkl'))
classes = joblib.load(os.path.join(BASE_DIR, 'model', 'classes.pkl'))

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get inputs from form
        # Note: These names 'radius', 'texture', etc., must match the 'name' attribute in index.html
        input_data = [
            float(request.form['radius']),
            float(request.form['texture']),
            float(request.form['perimeter']),
            float(request.form['area']),
            float(request.form['smoothness'])
        ]
        
        # Scale the input
        input_scaled = scaler.transform([input_data])
        
        # Predict
        prediction = model.predict(input_scaled)[0]
        result = classes[prediction]
        
        return render_template('index.html', prediction_text=f'Tumor is: {result}')
    except Exception as e:
        return render_template('index.html', prediction_text=f"Error: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)