"""
Model Evaluation Module for Predictive Maintenance
Comprehensive evaluation of trained models
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
    precision_recall_curve, average_precision_score
)
import joblib
import warnings
warnings.filterwarnings('ignore')


class ModelEvaluator:
    """Class for comprehensive model evaluation"""
    
    def __init__(self, model_path='models/best_model.pkl'):
        self.model = joblib.load(model_path)
        print(f"Model loaded from: {model_path}")
        
    def load_test_data(self, test_path='data/test.csv'):
        """Load test data"""
        self.test_data = pd.read_csv(test_path)
        print(f"Test data loaded: {self.test_data.shape}")
        return self.test_data
    
    def preprocess_test_data(self, preprocessor):
        """Preprocess test data using the preprocessor"""
        from preprocess import DataPreprocessor
        
        # Handle missing values
        self.test_data = preprocessor.handle_missing_values(self.test_data)
        
        # Create features
        self.test_data = preprocessor.create_features(self.test_data)
        
        # Prepare features
        X_test, y_test, rul_test = preprocessor.prepare_features(self.test_data, fit=False)
        
        self.X_test = X_test
        self.y_test = y_test
        self.rul_test = rul_test
        
        return X_test, y_test, rul_test
    
    def predict(self, X=None):
        """Make predictions on test data"""
        if X is None:
            X = self.X_test
        
        self.y_pred = self.model.predict(X)
        
        if hasattr(self.model, 'predict_proba'):
            self.y_pred_proba = self.model.predict_proba(X)[:, 1]
        else:
            self.y_pred_proba = None
        
        return self.y_pred
    
    def evaluate_basic_metrics(self):
        """Calculate basic classification metrics"""
        print("\n" + "="*50)
        print("BASIC METRICS")
        print("="*50)
        
        self.metrics = {
            'Accuracy': accuracy_score(self.y_test, self.y_pred),
            'Precision': precision_score(self.y_test, self.y_pred, zero_division=0),
            'Recall': recall_score(self.y_test, self.y_pred, zero_division=0),
            'F1 Score': f1_score(self.y_test, self.y_pred, zero_division=0)
        }
        
        if self.y_pred_proba is not None:
            self.metrics['ROC AUC'] = roc_auc_score(self.y_test, self.y_pred_proba)
            self.metrics['Average Precision'] = average_precision_score(self.y_test, self.y_pred_proba)
        
        for metric, value in self.metrics.items():
            print(f"{metric}: {value:.4f}")
        
        return self.metrics
    
    def print_classification_report(self):
        """Print detailed classification report"""
        print("\n" + "="*50)
        print("CLASSIFICATION REPORT")
        print("="*50)
        
        report = classification_report(self.y_test, self.y_pred, target_names=['No Failure', 'Failure'])
        print(report)
        
        return report
    
    def plot_confusion_matrix(self):
        """Plot confusion matrix"""
        cm = confusion_matrix(self.y_test, self.y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['No Failure', 'Failure'],
                    yticklabels=['No Failure', 'Failure'])
        plt.title('Confusion Matrix')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.tight_layout()
        plt.savefig('evaluation/confusion_matrix.png', dpi=150)
        plt.show()
        
        print("\nConfusion Matrix saved to: evaluation/confusion_matrix.png")
        return cm
    
    def plot_roc_curve(self):
        """Plot ROC curve"""
        if self.y_pred_proba is None:
            print("ROC curve not available - model doesn't support probability predictions")
            return None
        
        fpr, tpr, thresholds = roc_curve(self.y_test, self.y_pred_proba)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc='lower right')
        plt.tight_layout()
        plt.savefig('evaluation/roc_curve.png', dpi=150)
        plt.show()
        
        print("ROC curve saved to: evaluation/roc_curve.png")
        return fpr, tpr, roc_auc
    
    def plot_precision_recall_curve(self):
        """Plot Precision-Recall curve"""
        if self.y_pred_proba is None:
            print("Precision-Recall curve not available - model doesn't support probability predictions")
            return None
        
        precision, recall, thresholds = precision_recall_curve(self.y_test, self.y_pred_proba)
        avg_precision = average_precision_score(self.y_test, self.y_pred_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, color='blue', lw=2, 
                 label=f'Precision-Recall curve (AP = {avg_precision:.2f})')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.legend(loc='lower left')
        plt.tight_layout()
        plt.savefig('evaluation/precision_recall_curve.png', dpi=150)
        plt.show()
        
        print("Precision-Recall curve saved to: evaluation/precision_recall_curve.png")
        return precision, recall, avg_precision
    
    def plot_prediction_distribution(self):
        """Plot distribution of predictions"""
        plt.figure(figsize=(12, 5))
        
        # Prediction distribution
        plt.subplot(1, 2, 1)
        plt.hist(self.y_pred, bins=2, edgecolor='black', alpha=0.7)
        plt.title('Prediction Distribution')
        plt.xlabel('Prediction')
        plt.ylabel('Count')
        plt.xticks([0, 1], ['No Failure', 'Failure'])
        
        # Actual vs Predicted
        plt.subplot(1, 2, 2)
        categories = ['Actual\nNo Failure', 'Actual\nFailure', 'Predicted\nNo Failure', 'Predicted\nFailure']
        values = [
            np.sum(self.y_test == 0),
            np.sum(self.y_test == 1),
            np.sum(self.y_pred == 0),
            np.sum(self.y_pred == 1)
        ]
        plt.bar(categories, values, color=['blue', 'red', 'lightblue', 'lightcoral'])
        plt.title('Actual vs Predicted Distribution')
        plt.ylabel('Count')
        
        plt.tight_layout()
        plt.savefig('evaluation/prediction_distribution.png', dpi=150)
        plt.show()
        
        print("Prediction distribution saved to: evaluation/prediction_distribution.png")
    
    def analyze_failures(self):
        """Analyze the failure predictions in detail"""
        print("\n" + "="*50)
        print("FAILURE ANALYSIS")
        print("="*50)
        
        # True Positives (correctly predicted failures)
        tp = np.sum((self.y_pred == 1) & (self.y_test == 1))
        # False Positives (predicted failure but no failure)
        fp = np.sum((self.y_pred == 1) & (self.y_test == 0))
        # True Negatives (correctly predicted no failure)
        tn = np.sum((self.y_pred == 0) & (self.y_test == 0))
        # False Negatives (missed failures)
        fn = np.sum((self.y_pred == 0) & (self.y_test == 1))
        
        print(f"True Positives (Correct Failure Predictions): {tp}")
        print(f"False Positives (False Alarms): {fp}")
        print(f"True Negatives (Correct No-Failure Predictions): {tn}")
        print(f"False Negatives (Missed Failures): {fn}")
        
        # Failure detection rate
        if tp + fn > 0:
            detection_rate = tp / (tp + fn)
            print(f"\nFailure Detection Rate: {detection_rate:.2%}")
        
        # False alarm rate
        if fp + tn > 0:
            false_alarm_rate = fp / (fp + tn)
            print(f"False Alarm Rate: {false_alarm_rate:.2%}")
        
        return {'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn}
    
    def generate_report(self):
        """Generate comprehensive evaluation report"""
        print("\n" + "="*50)
        print("COMPREHENSIVE EVALUATION REPORT")
        print("="*50)
        
        # Basic metrics
        self.evaluate_basic_metrics()
        
        # Classification report
        self.print_classification_report()
        
        # Plots
        import os
        os.makedirs('evaluation', exist_ok=True)
        
        self.plot_confusion_matrix()
        self.plot_roc_curve()
        self.plot_precision_recall_curve()
        self.plot_prediction_distribution()
        
        # Failure analysis
        self.analyze_failures()
        
        print("\n" + "="*50)
        print("EVALUATION COMPLETE!")
        print("="*50)
        print("\nAll plots saved to: evaluation/")


def main():
    """Main evaluation function"""
    import os
    from preprocess import DataPreprocessor
    
    # Create evaluation directory
    os.makedirs('evaluation', exist_ok=True)
    
    # Load preprocessor
    preprocessor = DataPreprocessor()
    
    # Initialize evaluator
    evaluator = ModelEvaluator('models/best_model.pkl')
    
    # Load and preprocess test data
    evaluator.load_test_data('data/test.csv')
    evaluator.preprocess_test_data(preprocessor)
    
    # Make predictions
    evaluator.predict()
    
    # Generate comprehensive report
    evaluator.generate_report()


if __name__ == "__main__":
    main()
