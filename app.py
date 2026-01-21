from flask import Flask, render_template, request
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load the saved model and scaler
model_path = os.path.join('model', 'breast_cancer_model.pkl')
scaler_path = os.path.join('model', 'scaler.pkl')

model = joblib.load(model_path)
scaler = joblib.load(scaler_path)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Collect input features from the form
        feature_values = [float(x) for x in request.form.values()]
        final_features = np.array(feature_values).reshape(1, -1)
        
        # Apply the same scaling used during training
        scaled_features = scaler.transform(final_features)
        
        # Get prediction
        prediction = model.predict(scaled_features)
        output = "Malignant" if prediction[0] == 0 else "Benign"
        
        return render_template('index.html', prediction_text=f'Result: {output}')
    except Exception as e:
        return render_template('index.html', prediction_text=f'Error: {str(e)}')

if __name__ == "__main__":
    app.run(debug=True)