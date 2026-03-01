"""Quick prediction script to show results"""
import joblib
import pandas as pd
import numpy as np

# Load model and scaler
model = joblib.load('C:/Users/chgan/Desktop/predictive_maintenance/models/best_model.pkl')
scaler = joblib.load('C:/Users/chgan/Desktop/predictive_maintenance/models/scaler.pkl')

# Load test data
test_df = pd.read_csv('C:/Users/chgan/Desktop/predictive_maintenance/data/test.csv')

# Get features
exclude_cols = ['machine_id', 'failure', 'failure_probability', 'rul']
feature_cols = [col for col in test_df.columns if col not in exclude_cols]
X_test = test_df[feature_cols].values
X_test_scaled = scaler.transform(X_test)

# Make predictions
predictions = model.predict(X_test_scaled)
probabilities = model.predict_proba(X_test_scaled)[:, 1]

print('='*50)
print('PREDICTIVE MAINTENANCE - TEST RESULTS')
print('='*50)
print(f'Total samples: {len(predictions)}')
print(f'Predicted Failures: {sum(predictions)}')
print(f'Predicted Normal: {len(predictions) - sum(predictions)}')
print(f'Failure Rate: {sum(predictions)/len(predictions)*100:.1f}%')
print()
print('Sample Predictions (first 10):')
print('-'*50)
for i in range(10):
    status = 'FAILURE' if predictions[i] == 1 else 'Normal'
    prob = probabilities[i] * 100
    print(f'Sample {i+1}: {status} (Confidence: {prob:.1f}%)')
