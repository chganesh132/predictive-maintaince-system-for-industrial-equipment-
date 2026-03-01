"""
Model Training Module for Predictive Maintenance
Trains machine learning models for failure prediction
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score
from sklearn.model_selection import cross_val_score, GridSearchCV
import joblib
import os
import warnings
warnings.filterwarnings('ignore')


class MaintenanceModelTrainer:
    """Class for training predictive maintenance models"""
    
    def __init__(self):
        self.models = {}
        self.best_model = None
        self.results = {}
        
    def initialize_models(self):
        """Initialize different machine learning models"""
        self.models = {
            'Logistic Regression': LogisticRegression(
                max_iter=1000, 
                random_state=42,
                class_weight='balanced'
            ),
            'Random Forest': RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                class_weight='balanced',
                n_jobs=-1
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=42
            )
        }
        print(f"Initialized {len(self.models)} models:")
        for name in self.models.keys():
            print(f"  - {name}")
    
    def train_models(self, X_train, y_train):
        """Train all initialized models"""
        print("\n" + "="*50)
        print("TRAINING MODELS")
        print("="*50)
        
        for name, model in self.models.items():
            print(f"\nTraining {name}...")
            
            # Train the model
            model.fit(X_train, y_train)
            
            # Perform cross-validation
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='f1')
            
            print(f"  Cross-validation F1 Score: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")
            
            # Store results
            self.results[name] = {
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std()
            }
        
        return self.results
    
    def evaluate_models(self, X_val, y_val):
        """Evaluate all trained models on validation set"""
        print("\n" + "="*50)
        print("MODEL EVALUATION")
        print("="*50)
        
        evaluation_results = {}
        
        for name, model in self.models.items():
            # Make predictions
            y_pred = model.predict(X_val)
            y_pred_proba = model.predict_proba(X_val)[:, 1] if hasattr(model, 'predict_proba') else None
            
            # Calculate metrics
            accuracy = accuracy_score(y_val, y_pred)
            precision = precision_score(y_val, y_pred, zero_division=0)
            recall = recall_score(y_val, y_pred, zero_division=0)
            f1 = f1_score(y_val, y_pred, zero_division=0)
            
            roc_auc = None
            if y_pred_proba is not None:
                roc_auc = roc_auc_score(y_val, y_pred_proba)
            
            # Confusion matrix
            cm = confusion_matrix(y_val, y_pred)
            
            evaluation_results[name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'roc_auc': roc_auc,
                'confusion_matrix': cm
            }
            
            # Print results
            print(f"\n{name}:")
            print(f"  Accuracy:  {accuracy:.4f}")
            print(f"  Precision: {precision:.4f}")
            print(f"  Recall:    {recall:.4f}")
            print(f"  F1 Score:  {f1:.4f}")
            if roc_auc:
                print(f"  ROC AUC:   {roc_auc:.4f}")
            print(f"  Confusion Matrix:\n{cm}")
        
        self.evaluation_results = evaluation_results
        return evaluation_results
    
    def select_best_model(self):
        """Select the best model based on F1 score"""
        best_name = None
        best_f1 = 0
        
        for name, results in self.evaluation_results.items():
            if results['f1_score'] > best_f1:
                best_f1 = results['f1_score']
                best_name = name
        
        self.best_model = self.models[best_name]
        self.best_model_name = best_name
        
        print(f"\nBest Model: {best_name} with F1 Score: {best_f1:.4f}")
        
        return self.best_model
    
    def tune_hyperparameters(self, X_train, y_train):
        """Perform hyperparameter tuning for the best model"""
        print("\n" + "="*50)
        print("HYPERPARAMETER TUNING")
        print("="*50)
        
        # Define parameter grid for Random Forest
        param_grid = {
            'n_estimators': [50, 100, 150],
            'max_depth': [5, 10, 15],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        }
        
        # Use Random Forest for tuning
        rf_model = RandomForestClassifier(random_state=42, class_weight='balanced', n_jobs=-1)
        
        print("Performing Grid Search...")
        grid_search = GridSearchCV(
            rf_model, 
            param_grid, 
            cv=5, 
            scoring='f1',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        print(f"\nBest Parameters: {grid_search.best_params_}")
        print(f"Best F1 Score: {grid_search.best_score_:.4f}")
        
        # Update the best model
        self.best_model = grid_search.best_estimator_
        self.models['Random Forest (Tuned)'] = self.best_model
        
        return grid_search.best_params_
    
    def save_model(self, model_path='models/best_model.pkl'):
        """Save the trained model to disk"""
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        joblib.dump(self.best_model, model_path)
        print(f"\nModel saved to: {model_path}")
        return model_path
    
    def plot_feature_importance(self, feature_names=None):
        """Plot feature importance for tree-based models"""
        if hasattr(self.best_model, 'feature_importances_'):
            plt.figure(figsize=(12, 6))
            
            importances = self.best_model.feature_importances_
            if feature_names is None:
                feature_names = [f'Feature {i}' for i in range(len(importances))]
            
            # Sort by importance
            indices = np.argsort(importances)[::-1]
            
            plt.title('Feature Importance')
            plt.bar(range(len(importances)), importances[indices])
            plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=45)
            plt.tight_layout()
            plt.savefig('models/feature_importance.png', dpi=150)
            plt.show()
            print("Feature importance plot saved to: models/feature_importance.png")
    
    def plot_model_comparison(self):
        """Plot comparison of all models"""
        if not hasattr(self, 'evaluation_results'):
            print("No evaluation results available. Run evaluate_models first.")
            return
        
        model_names = list(self.evaluation_results.keys())
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.ravel()
        
        for idx, metric in enumerate(metrics):
            values = [self.evaluation_results[name][metric] for name in model_names]
            axes[idx].bar(model_names, values)
            axes[idx].set_title(f'{metric.replace("_", " ").title()}')
            axes[idx].set_ylim(0, 1)
            axes[idx].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig('models/model_comparison.png', dpi=150)
        plt.show()
        print("Model comparison plot saved to: models/model_comparison.png")


def main():
    """Main training function"""
    print("="*50)
    print("PREDICTIVE MAINTENANCE MODEL TRAINING")
    print("="*50)
    
    # Import preprocessing
    from preprocess import DataPreprocessor
    
    # Initialize preprocessor and load data
    preprocessor = DataPreprocessor()
    X_train, X_val, y_train, y_val, X_test, y_test, rul_test = preprocessor.preprocess_pipeline()
    
    # Initialize trainer
    trainer = MaintenanceModelTrainer()
    trainer.initialize_models()
    
    # Train models
    trainer.train_models(X_train, y_train)
    
    # Evaluate models
    trainer.evaluate_models(X_val, y_val)
    
    # Select best model
    trainer.select_best_model()
    
    # Save the model
    trainer.save_model('models/best_model.pkl')
    
    # Plot results
    trainer.plot_model_comparison()
    trainer.plot_feature_importance(preprocessor.feature_columns)
    
    print("\n" + "="*50)
    print("TRAINING COMPLETE!")
    print("="*50)


if __name__ == "__main__":
    main()
