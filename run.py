"""
Simple runner script for Predictive Maintenance Pipeline
Uses absolute paths to ensure data files are found
"""

import sys
import os

# Add the project directory to path
PROJECT_DIR = 'C:/Users/chgan/Desktop/predictive_maintenance'
sys.path.insert(0, PROJECT_DIR)

# Change to project directory
os.chdir(PROJECT_DIR)

print("="*60)
print("PREDICTIVE MAINTENANCE MODEL TRAINING")
print("="*60)

# Step 1: Import modules
print("\n[1/5] Importing modules...")
from preprocess import DataPreprocessor
from train import MaintenanceModelTrainer

# Step 2: Preprocess data
print("\n[2/5] Preprocessing data...")
preprocessor = DataPreprocessor()

# Use absolute paths for data
X_train, X_val, y_train, y_val, X_test, y_test, rul_test = preprocessor.preprocess_pipeline(
    train_path='C:/Users/chgan/Desktop/predictive_maintenance/data/train.csv',
    test_path='C:/Users/chgan/Desktop/predictive_maintenance/data/test.csv'
)

print(f"\nData shapes:")
print(f"  X_train: {X_train.shape}")
print(f"  X_val: {X_val.shape}")
print(f"  X_test: {X_test.shape}")

# Step 3: Train model
print("\n[3/5] Training model...")
trainer = MaintenanceModelTrainer()
trainer.initialize_models()
trainer.train_models(X_train, y_train)

# Step 4: Evaluate and select best model
print("\n[4/5] Evaluating models...")
trainer.evaluate_models(X_val, y_val)
trainer.select_best_model()

# Save the model with absolute path
model_path = 'C:/Users/chgan/Desktop/predictive_maintenance/models/best_model.pkl'
os.makedirs(os.path.dirname(model_path), exist_ok=True)
trainer.save_model(model_path)

# Step 5: Plot results
print("\n[5/5] Generating plots...")
try:
    trainer.plot_model_comparison()
    trainer.plot_feature_importance(preprocessor.feature_columns)
except Exception as e:
    print(f"Warning: Could not generate plots: {e}")

print("\n" + "="*60)
print("TRAINING COMPLETE!")
print("="*60)
print(f"\nModel saved to: {model_path}")
