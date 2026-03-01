"""
Flask Web Application for Predictive Maintenance
Backend API for real-time predictions
"""

from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import numpy as np
import os

app = Flask(__name__)

# Load model and scaler
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'best_model.pkl')
SCALER_PATH = os.path.join(os.path.dirname(__file__), 'models', 'scaler.pkl')

# Load model at startup
try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None
    scaler = None

# Feature columns
FEATURE_COLS = ['temperature', 'vibration', 'pressure', 'rpm', 'voltage', 
                'current', 'oil_quality', 'operating_time', 'power', 
                'temp_rise_rate', 'efficiency']


@app.route('/')
def index():
    """Render the main page"""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """API endpoint for making predictions"""
    if model is None or scaler is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    try:
        # Get JSON data
        data = request.get_json()
        
        # Extract features
        features = []
        for col in FEATURE_COLS:
            if col in data:
                features.append(float(data[col]))
            else:
                return jsonify({'error': f'Missing feature: {col}'}), 400
        
        # Create DataFrame
        input_df = pd.DataFrame([features], columns=FEATURE_COLS)
        
        # Scale features
        input_scaled = scaler.transform(input_df)
        
        # Make prediction
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0]
        
        # Determine risk level
        failure_prob = probability[1] * 100
        if failure_prob > 70:
            risk_level = "HIGH"
            recommendation = "Immediate maintenance required!"
        elif failure_prob > 40:
            risk_level = "MEDIUM"
            recommendation = "Schedule maintenance within 1 week"
        else:
            risk_level = "LOW"
            recommendation = "Continue normal operation"
        
        # Response
        result = {
            'prediction': 'FAILURE' if prediction == 1 else 'NORMAL',
            'failure_probability': round(failure_prob, 2),
            'normal_probability': round(probability[0] * 100, 2),
            'risk_level': risk_level,
            'recommendation': recommendation
        }
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    """API endpoint for batch predictions"""
    if model is None or scaler is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    try:
        data = request.get_json()
        records = data.get('records', [])
        
        results = []
        for record in records:
            features = [float(record.get(col, 0)) for col in FEATURE_COLS]
            input_scaled = scaler.transform([features])
            prediction = model.predict(input_scaled)[0]
            probability = model.predict_proba(input_scaled)[0]
            
            results.append({
                'prediction': 'FAILURE' if prediction == 1 else 'NORMAL',
                'failure_probability': round(probability[1] * 100, 2)
            })
        
        return jsonify({'results': results})
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True, port=5000)
