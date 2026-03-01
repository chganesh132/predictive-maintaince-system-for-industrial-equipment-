"""
Prediction Module for Predictive Maintenance
Real-time prediction functionality for industrial equipment
"""

import numpy as np
import pandas as pd
import joblib
import os
import warnings
warnings.filterwarnings('ignore')


class MaintenancePredictor:
    """Class for making real-time predictions"""
    
    def __init__(self, model_path='models/best_model.pkl'):
        """Initialize the predictor with a trained model"""
        if os.path.exists(model_path):
            self.model = joblib.load(model_path)
            print(f"Model loaded from: {model_path}")
        else:
            raise FileNotFoundError(f"Model not found at: {model_path}")
        
        self.feature_names = None
        
    def load_preprocessor(self, preprocessor_path='models/preprocessor.pkl'):
        """Load the preprocessor"""
        if os.path.exists(preprocessor_path):
            self.scaler = joblib.load(preprocessor_path)
            print(f"Preprocessor loaded from: {preprocessor_path}")
        else:
            print("Preprocessor not found. Using default settings.")
            from sklearn.preprocessing import StandardScaler
            self.scaler = StandardScaler()
    
    def predict_single(self, sensor_data):
        """
        Predict failure for a single equipment instance
        
        Parameters:
        -----------
        sensor_data : dict
            Dictionary containing sensor readings
            
        Returns:
        --------
        dict : Prediction results
        """
        # Create DataFrame from input
        input_df = pd.DataFrame([sensor_data])
        
        # Make prediction
        prediction = self.model.predict(input_df)[0]
        
        # Get probability if available
        if hasattr(self.model, 'predict_proba'):
            probability = self.model.predict_proba(input_df)[0]
            confidence = max(probability)
        else:
            confidence = None
        
        # Interpret results
        if prediction == 1:
            status = "FAILURE PREDICTED"
            recommendation = "Immediate maintenance required!"
        else:
            status = "Normal Operation"
            recommendation = "Continue normal operation"
        
        result = {
            'prediction': int(prediction),
            'status': status,
            'confidence': float(confidence) if confidence else None,
            'recommendation': recommendation
        }
        
        return result
    
    def predict_batch(self, sensor_data_list):
        """
        Predict failures for multiple equipment instances
        
        Parameters:
        -----------
        sensor_data_list : list
            List of dictionaries containing sensor readings
            
        Returns:
        --------
        pd.DataFrame : Prediction results
        """
        # Create DataFrame from input
        input_df = pd.DataFrame(sensor_data_list)
        
        # Make predictions
        predictions = self.model.predict(input_df)
        
        # Get probabilities if available
        if hasattr(self.model, 'predict_proba'):
            probabilities = self.model.predict_proba(input_df)[:, 1]
        else:
            probabilities = None
        
        # Create results DataFrame
        results = pd.DataFrame({
            'prediction': predictions,
            'status': ['FAILURE' if p == 1 else 'Normal' for p in predictions]
        })
        
        if probabilities is not None:
            results['failure_probability'] = probabilities
            results['confidence'] = [max(p, 1-p) for p in probabilities]
        
        return results
    
    def get_risk_level(self, sensor_data):
        """
        Get risk level based on sensor readings
        
        Parameters:
        -----------
        sensor_data : dict
            Dictionary containing sensor readings
            
        Returns:
        --------
        str : Risk level (Low, Medium, High, Critical)
        """
        # Calculate risk score based on sensor thresholds
        risk_score = 0
        
        # Temperature risk
        if sensor_data.get('temperature', 0) > 90:
            risk_score += 3
        elif sensor_data.get('temperature', 0) > 75:
            risk_score += 1
            
        # Vibration risk
        if sensor_data.get('vibration', 0) > 0.8:
            risk_score += 3
        elif sensor_data.get('vibration', 0) > 0.5:
            risk_score += 1
            
        # Oil quality risk
        if sensor_data.get('oil_quality', 100) < 60:
            risk_score += 3
        elif sensor_data.get('oil_quality', 100) < 80:
            risk_score += 1
            
        # Current risk
        if sensor_data.get('current', 0) > 20:
            risk_score += 2
        elif sensor_data.get('current', 0) > 15:
            risk_score += 1
            
        # Operating time risk
        if sensor_data.get('operating_time', 0) > 800:
            risk_score += 2
        elif sensor_data.get('operating_time', 0) > 500:
            risk_score += 1
        
        # Determine risk level
        if risk_score >= 8:
            return "CRITICAL"
        elif risk_score >= 5:
            return "HIGH"
        elif risk_score >= 2:
            return "MEDIUM"
        else:
            return "LOW"
    
    def analyze_equipment_health(self, sensor_data):
        """
        Comprehensive health analysis of equipment
        
        Parameters:
        -----------
        sensor_data : dict
            Dictionary containing sensor readings
            
        Returns:
        --------
        dict : Health analysis results
        """
        analysis = {}
        
        # Temperature analysis
        temp = sensor_data.get('temperature', 0)
        if temp > 85:
            analysis['temperature'] = {'status': 'CRITICAL', 'value': temp, 'threshold': 85}
        elif temp > 70:
            analysis['temperature'] = {'status': 'WARNING', 'value': temp, 'threshold': 70}
        else:
            analysis['temperature'] = {'status': 'NORMAL', 'value': temp, 'threshold': 70}
            
        # Vibration analysis
        vib = sensor_data.get('vibration', 0)
        if vib > 0.8:
            analysis['vibration'] = {'status': 'CRITICAL', 'value': vib, 'threshold': 0.8}
        elif vib > 0.5:
            analysis['vibration'] = {'status': 'WARNING', 'value': vib, 'threshold': 0.5}
        else:
            analysis['vibration'] = {'status': 'NORMAL', 'value': vib, 'threshold': 0.5}
            
        # Pressure analysis
        pressure = sensor_data.get('pressure', 0)
        if pressure < 70 or pressure > 130:
            analysis['pressure'] = {'status': 'WARNING', 'value': pressure, 'normal_range': '70-130'}
        else:
            analysis['pressure'] = {'status': 'NORMAL', 'value': pressure, 'normal_range': '70-130'}
            
        # Oil quality analysis
        oil = sensor_data.get('oil_quality', 100)
        if oil < 60:
            analysis['oil_quality'] = {'status': 'CRITICAL', 'value': oil, 'threshold': 60}
        elif oil < 80:
            analysis['oil_quality'] = {'status': 'WARNING', 'value': oil, 'threshold': 80}
        else:
            analysis['oil_quality'] = {'status': 'NORMAL', 'value': oil, 'threshold': 80}
            
        # Overall risk level
        analysis['overall_risk'] = self.get_risk_level(sensor_data)
        
        # Prediction
        prediction = self.predict_single(sensor_data)
        analysis['prediction'] = prediction
        
        return analysis


def demo_predictions():
    """Demonstrate prediction functionality with sample data"""
    print("="*50)
    print("PREDICTIVE MAINTENANCE - PREDICTION DEMO")
    print("="*50)
    
    # Create predictor
    predictor = MaintenancePredictor('models/best_model.pkl')
    
    # Sample sensor data (normal operation)
    normal_data = {
        'temperature': 60,
        'vibration': 0.3,
        'pressure': 100,
        'rpm': 3000,
        'voltage': 220,
        'current': 12,
        'oil_quality': 95,
        'operating_time': 200,
        'power': 2640,
        'temp_rise_rate': 0.5,
        'efficiency': 113.6
    }
    
    # Sample sensor data (potential failure)
    warning_data = {
        'temperature': 85,
        'vibration': 0.9,
        'pressure': 85,
        'rpm': 2700,
        'voltage': 210,
        'current': 19,
        'oil_quality': 65,
        'operating_time': 800,
        'power': 3990,
        'temp_rise_rate': 1.2,
        'efficiency': 72.3
    }
    
    # Sample sensor data (critical)
    critical_data = {
        'temperature': 105,
        'vibration': 1.5,
        'pressure': 60,
        'rpm': 1500,
        'voltage': 180,
        'current': 25,
        'oil_quality': 45,
        'operating_time': 1200,
        'power': 4500,
        'temp_rise_rate': 2.5,
        'efficiency': 40.0
    }
    
    print("\n--- Normal Equipment ---")
    result = predictor.predict_single(normal_data)
    print(f"Prediction: {result['status']}")
    print(f"Confidence: {result['confidence']:.2%}" if result['confidence'] else "N/A")
    print(f"Recommendation: {result['recommendation']}")
    
    health = predictor.analyze_equipment_health(normal_data)
    print(f"Risk Level: {health['overall_risk']}")
    
    print("\n--- Warning Equipment ---")
    result = predictor.predict_single(warning_data)
    print(f"Prediction: {result['status']}")
    print(f"Confidence: {result['confidence']:.2%}" if result['confidence'] else "N/A")
    print(f"Recommendation: {result['recommendation']}")
    
    health = predictor.analyze_equipment_health(warning_data)
    print(f"Risk Level: {health['overall_risk']}")
    
    print("\n--- Critical Equipment ---")
    result = predictor.predict_single(critical_data)
    print(f"Prediction: {result['status']}")
    print(f"Confidence: {result['confidence']:.2%}" if result['confidence'] else "N/A")
    print(f"Recommendation: {result['recommendation']}")
    
    health = predictor.analyze_equipment_health(critical_data)
    print(f"Risk Level: {health['overall_risk']}")


def main():
    """Main function"""
    demo_predictions()


if __name__ == "__main__":
    main()
