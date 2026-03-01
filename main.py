"""
Main Pipeline for Predictive Maintenance
Runs the complete pipeline: data generation, training, evaluation
"""

import os
import sys


def print_header(title):
    """Print a formatted header"""
    print("\n" + "="*60)
    print(f"  {title}")
    print("="*60 + "\n")


def step1_generate_data():
    """Step 1: Generate synthetic data"""
    print_header("STEP 1: Generating Synthetic Data")
    
    from generate_data import generate_sensor_data, save_data
    
    # Generate data
    print("Generating synthetic sensor data...")
    data = generate_sensor_data(n_samples=10000, n_machines=100, random_state=42)
    
    # Display info
    print(f"\nDataset Shape: {data.shape}")
    print(f"\nFeatures: {list(data.columns)}")
    print(f"\nTarget Distribution:")
    print(data['failure'].value_counts())
    print(f"Failure Rate: {data['failure'].mean():.2%}")
    
    # Save data
    print("\nSaving data...")
    train_data, test_data = save_data(data, 'data')
    
    print("✓ Data generation complete!")
    return train_data, test_data


def step2_preprocess_data():
    """Step 2: Preprocess data"""
    print_header("STEP 2: Preprocessing Data")
    
    from preprocess import DataPreprocessor
    
    preprocessor = DataPreprocessor()
    
    # Load and preprocess
    print("Loading data...")
    train_data, test_data = preprocessor.load_data('data/train.csv', 'data/test.csv')
    
    # Explore data
    print("\nExploring training data...")
    preprocessor.explore_data(train_data)
    
    # Handle missing values
    print("\nHandling missing values...")
    train_data = preprocessor.handle_missing_values(train_data)
    test_data = preprocessor.handle_missing_values(test_data)
    
    # Create features
    print("\nCreating engineered features...")
    train_data = preprocessor.create_features(train_data)
    test_data = preprocessor.create_features(test_data)
    
    # Prepare features
    print("\nPreparing features for ML...")
    X_train, y_train, _ = preprocessor.prepare_features(train_data, fit=True)
    X_test, y_test, rul_test = preprocessor.prepare_features(test_data, fit=False)
    
    # Split data
    X_train, X_val, y_train, y_val = preprocessor.split_data(X_train, y_train)
    
    print(f"\n✓ Preprocessing complete!")
    print(f"  Training samples: {X_train.shape[0]}")
    print(f"  Validation samples: {X_val.shape[0]}")
    print(f"  Test samples: {X_test.shape[0]}")
    
    return X_train, X_val, y_train, y_val, X_test, y_test, rul_test, preprocessor


def step3_train_model(X_train, y_train, X_val, y_val):
    """Step 3: Train models"""
    print_header("STEP 3: Training Models")
    
    from train import MaintenanceModelTrainer
    
    # Initialize trainer
    trainer = MaintenanceModelTrainer()
    trainer.initialize_models()
    
    # Train models
    print("\nTraining all models...")
    trainer.train_models(X_train, y_train)
    
    # Evaluate models
    print("\nEvaluating models on validation set...")
    trainer.evaluate_models(X_val, y_val)
    
    # Select best model
    print("\nSelecting best model...")
    trainer.select_best_model()
    
    # Tune hyperparameters
    print("\nTuning hyperparameters...")
    trainer.tune_hyperparameters(X_train, y_train)
    
    # Save model
    print("\nSaving model...")
    model_path = trainer.save_model('models/best_model.pkl')
    
    # Save preprocessor
    import joblib
    joblib.dump(trainer, 'models/trainer.pkl')
    
    # Plot results
    print("\nGenerating plots...")
    trainer.plot_model_comparison()
    trainer.plot_feature_importance()
    
    print("✓ Training complete!")
    return trainer


def step4_evaluate_model(X_test, y_test):
    """Step 4: Evaluate model"""
    print_header("STEP 4: Evaluating Model")
    
    from evaluate import ModelEvaluator
    
    # Create evaluation directory
    os.makedirs('evaluation', exist_ok=True)
    
    # Initialize evaluator
    evaluator = ModelEvaluator('models/best_model.pkl')
    
    # Set test data
    evaluator.X_test = X_test
    evaluator.y_test = y_test
    
    # Make predictions
    print("\nMaking predictions on test set...")
    evaluator.predict()
    
    # Generate comprehensive report
    print("\nGenerating evaluation report...")
    evaluator.evaluate_basic_metrics()
    evaluator.print_classification_report()
    evaluator.plot_confusion_matrix()
    evaluator.plot_roc_curve()
    evaluator.plot_precision_recall_curve()
    evaluator.analyze_failures()
    
    print("✓ Evaluation complete!")
    print(f"\nEvaluation plots saved to: evaluation/")


def step5_demo_predictions():
    """Step 5: Demo predictions"""
    print_header("STEP 5: Demo Predictions")
    
    from predict import MaintenancePredictor
    
    # Create predictor
    predictor = MaintenancePredictor('models/best_model.pkl')
    
    # Sample data
    print("\n--- Sample 1: Normal Equipment ---")
    normal_data = {
        'temperature': 60, 'vibration': 0.3, 'pressure': 100,
        'rpm': 3000, 'voltage': 220, 'current': 12,
        'oil_quality': 95, 'operating_time': 200,
        'power': 2640, 'temp_rise_rate': 0.5, 'efficiency': 113.6
    }
    result = predictor.predict_single(normal_data)
    print(f"Status: {result['status']}")
    print(f"Recommendation: {result['recommendation']}")
    
    print("\n--- Sample 2: Warning Equipment ---")
    warning_data = {
        'temperature': 85, 'vibration': 0.9, 'pressure': 85,
        'rpm': 2700, 'voltage': 210, 'current': 19,
        'oil_quality': 65, 'operating_time': 800,
        'power': 3990, 'temp_rise_rate': 1.2, 'efficiency': 72.3
    }
    result = predictor.predict_single(warning_data)
    print(f"Status: {result['status']}")
    print(f"Recommendation: {result['recommendation']}")
    
    print("\n--- Sample 3: Critical Equipment ---")
    critical_data = {
        'temperature': 105, 'vibration': 1.5, 'pressure': 60,
        'rpm': 1500, 'voltage': 180, 'current': 25,
        'oil_quality': 45, 'operating_time': 1200,
        'power': 4500, 'temp_rise_rate': 2.5, 'efficiency': 40.0
    }
    result = predictor.predict_single(critical_data)
    print(f"Status: {result['status']}")
    print(f"Recommendation: {result['recommendation']}")
    
    print("\n✓ Demo complete!")


def main():
    """Main pipeline function"""
    print_header("PREDICTIVE MAINTENANCE PIPELINE")
    print("This pipeline will:")
    print("1. Generate synthetic industrial sensor data")
    print("2. Preprocess and prepare data for ML")
    print("3. Train and evaluate multiple models")
    print("4. Select and save the best model")
    print("5. Demonstrate real-time predictions")
    
    input("\nPress Enter to continue...")
    
    try:
        # Step 1: Generate data
        step1_generate_data()
        
        # Step 2: Preprocess data
        X_train, X_val, y_train, y_val, X_test, y_test, rul_test, preprocessor = step2_preprocess_data()
        
        # Step 3: Train model
        trainer = step3_train_model(X_train, y_train, X_val, y_val)
        
        # Step 4: Evaluate model
        step4_evaluate_model(X_test, y_test)
        
        # Step 5: Demo predictions
        step5_demo_predictions()
        
        # Final summary
        print_header("PIPELINE COMPLETE!")
        print("✓ All steps completed successfully!")
        print("\nOutput files:")
        print("  - data/train.csv, data/test.csv (datasets)")
        print("  - models/best_model.pkl (trained model)")
        print("  - models/model_comparison.png (model comparison)")
        print("  - models/feature_importance.png (feature importance)")
        print("  - evaluation/*.png (evaluation plots)")
        print("\nTo run predictions: python predict.py")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
