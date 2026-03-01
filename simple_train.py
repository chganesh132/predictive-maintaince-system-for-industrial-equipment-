"""
Simple training script with output logging
"""
import sys
import os
import logging

# Set up logging to file
logging.basicConfig(
    filename='C:/Users/chgan/Desktop/predictive_maintenance/training.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

# Also print to console
console = logging.StreamHandler()
console.setLevel(logging.INFO)
logging.getLogger('').addHandler(console)

logger = logging.getLogger(__name__)

try:
    logger.info("Starting training script...")
    
    # Import required libraries
    import pandas as pd
    import numpy as np
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    import joblib
    
    # Load data
    logger.info("Loading data...")
    train_df = pd.read_csv('C:/Users/chgan/Desktop/predictive_maintenance/data/train.csv')
    test_df = pd.read_csv('C:/Users/chgan/Desktop/predictive_maintenance/data/test.csv')
    
    logger.info(f"Train shape: {train_df.shape}, Test shape: {test_df.shape}")
    
    # Prepare features
    exclude_cols = ['machine_id', 'failure', 'failure_probability', 'rul']
    feature_cols = [col for col in train_df.columns if col not in exclude_cols]
    logger.info(f"Features: {feature_cols}")
    
    X_train = train_df[feature_cols].values
    y_train = train_df['failure'].values
    X_test = test_df[feature_cols].values
    y_test = test_df['failure'].values
    
    # Scale features
    logger.info("Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    logger.info("Training Random Forest model...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        class_weight='balanced',
        n_jobs=-1
    )
    model.fit(X_train_scaled, y_train)
    
    # Evaluate
    train_score = model.score(X_train_scaled, y_train)
    test_score = model.score(X_test_scaled, y_test)
    logger.info(f"Train accuracy: {train_score:.4f}")
    logger.info(f"Test accuracy: {test_score:.4f}")
    
    # Save model
    model_path = 'C:/Users/chgan/Desktop/predictive_maintenance/models/best_model.pkl'
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(model, model_path)
    logger.info(f"Model saved to: {model_path}")
    
    # Save scaler
    scaler_path = 'C:/Users/chgan/Desktop/predictive_maintenance/models/scaler.pkl'
    joblib.dump(scaler, scaler_path)
    logger.info(f"Scaler saved to: {scaler_path}")
    
    logger.info("Training complete!")
    
except Exception as e:
    logger.error(f"Error: {str(e)}")
    import traceback
    traceback.print_exc()
