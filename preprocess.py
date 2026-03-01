"""
Data Preprocessing Module for Predictive Maintenance
Handles data cleaning, normalization, and feature engineering
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')


class DataPreprocessor:
    """Class for preprocessing industrial sensor data"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.feature_columns = None
        self.target_column = 'failure'
        
    def load_data(self, train_path='data/train.csv', test_path='data/test.csv'):
        """Load training and test data from CSV files"""
        train_data = pd.read_csv(train_path)
        test_data = pd.read_csv(test_path)
        
        print(f"Training data shape: {train_data.shape}")
        print(f"Test data shape: {test_data.shape}")
        
        return train_data, test_data
    
    def explore_data(self, data):
        """Explore the dataset and print summary statistics"""
        print("\n" + "="*50)
        print("DATA EXPLORATION")
        print("="*50)
        
        print("\nDataset Shape:", data.shape)
        print("\nColumn Names:")
        print(data.columns.tolist())
        
        print("\nData Types:")
        print(data.dtypes)
        
        print("\nMissing Values:")
        print(data.isnull().sum())
        
        print("\nStatistical Summary:")
        print(data.describe())
        
        print("\nTarget Distribution:")
        print(data['failure'].value_counts())
        print(f"Failure Rate: {data['failure'].mean():.2%}")
        
        return data
    
    def handle_missing_values(self, data):
        """Handle missing values in the dataset"""
        # Check for missing values
        missing = data.isnull().sum()
        
        if missing.sum() > 0:
            print("\nHandling missing values...")
            # Fill numeric columns with median
            for col in data.select_dtypes(include=[np.number]).columns:
                if data[col].isnull().sum() > 0:
                    data[col].fillna(data[col].median(), inplace=True)
        
        return data
    
    def remove_outliers(self, data, columns=None, method='iqr', threshold=3):
        """Remove outliers from the dataset"""
        if columns is None:
            columns = ['temperature', 'vibration', 'pressure', 'rpm', 'current']
        
        print("\nRemoving outliers...")
        original_size = len(data)
        
        for col in columns:
            if col in data.columns:
                if method == 'iqr':
                    Q1 = data[col].quantile(0.25)
                    Q3 = data[col].quantile(0.75)
                    IQR = Q3 - Q1
                    lower_bound = Q1 - threshold * IQR
                    upper_bound = Q3 + threshold * IQR
                    data = data[(data[col] >= lower_bound) & (data[col] <= upper_bound)]
                elif method == 'zscore':
                    z_scores = np.abs((data[col] - data[col].mean()) / data[col].std())
                    data = data[z_scores < threshold]
        
        print(f"Removed {original_size - len(data)} outliers")
        return data
    
    def create_features(self, data):
        """Create additional features from existing ones"""
        print("\nCreating engineered features...")
        
        # Temperature anomaly indicator
        data['temp_anomaly'] = (data['temperature'] > 80).astype(int)
        
        # Vibration anomaly indicator
        data['vibration_anomaly'] = (data['vibration'] > 0.7).astype(int)
        
        # Combined stress indicator
        data['stress_index'] = (
            data['temp_anomaly'] + 
            data['vibration_anomaly'] + 
            (data['oil_quality'] < 80).astype(int) +
            (data['current'] > 17).astype(int)
        )
        
        # Power efficiency ratio
        data['power_efficiency'] = data['power'] / (data['rpm'] + 1)
        
        # Age category
        data['age_category'] = pd.cut(
            data['operating_time'], 
            bins=[0, 200, 500, 1000, float('inf')],
            labels=[0, 1, 2, 3]
        ).astype(int)
        
        # RUL category (for classification)
        data['rul_category'] = pd.cut(
            data['rul'],
            bins=[0, 30, 90, 180, float('inf')],
            labels=[0, 1, 2, 3]  # Critical, Warning, Normal, Good
        ).astype(int)
        
        return data
    
    def prepare_features(self, data, fit=True):
        """Prepare features for machine learning"""
        # Exclude non-feature columns
        exclude_cols = ['machine_id', 'failure', 'failure_probability', 'rul']
        
        # Get feature columns
        if self.feature_columns is None:
            self.feature_columns = [
                col for col in data.columns 
                if col not in exclude_cols and data[col].dtype in ['int64', 'float64']
            ]
        
        print(f"\nUsing {len(self.feature_columns)} features:")
        print(self.feature_columns)
        
        # Extract features and target
        X = data[self.feature_columns].copy()
        y = data['failure'].values if 'failure' in data.columns else None
        rul = data['rul'].values if 'rul' in data.columns else None
        
        # Scale features
        if fit:
            X_scaled = self.scaler.fit_transform(X)
        else:
            X_scaled = self.scaler.transform(X)
        
        return X_scaled, y, rul
    
    def split_data(self, X, y, test_size=0.2, random_state=42):
        """Split data into training and validation sets"""
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"\nTraining set size: {len(X_train)}")
        print(f"Validation set size: {len(X_val)}")
        
        return X_train, X_val, y_train, y_val
    
    def preprocess_pipeline(self, train_path='data/train.csv', test_path='data/test.csv'):
        """Complete preprocessing pipeline"""
        # Load data
        print("Loading data...")
        train_data, test_data = self.load_data(train_path, test_path)
        
        # Explore training data
        self.explore_data(train_data)
        
        # Handle missing values
        train_data = self.handle_missing_values(train_data)
        test_data = self.handle_missing_values(test_data)
        
        # Create features
        train_data = self.create_features(train_data)
        test_data = self.create_features(test_data)
        
        # Prepare features
        X_train, y_train, _ = self.prepare_features(train_data, fit=True)
        X_test, y_test, rul_test = self.prepare_features(test_data, fit=False)
        
        # Split training data
        X_train, X_val, y_train, y_val = self.split_data(X_train, y_train)
        
        return X_train, X_val, y_train, y_val, X_test, y_test, rul_test


def main():
    """Test the preprocessing module"""
    preprocessor = DataPreprocessor()
    
    # Run preprocessing pipeline
    X_train, X_val, y_train, y_val, X_test, y_test, rul_test = preprocessor.preprocess_pipeline()
    
    print("\n" + "="*50)
    print("PREPROCESSING COMPLETE")
    print("="*50)
    print(f"X_train shape: {X_train.shape}")
    print(f"X_val shape: {X_val.shape}")
    print(f"X_test shape: {X_test.shape}")


if __name__ == "__main__":
    main()
