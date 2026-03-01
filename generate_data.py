"""
Synthetic Data Generator for Predictive Maintenance
Generates realistic industrial sensor data with failure patterns
"""

import numpy as np
import pandas as pd
import os

def generate_sensor_data(n_samples=10000, n_machines=100, random_state=42):
    """
    Generate synthetic sensor data for industrial equipment
    
    Parameters:
    -----------
    n_samples : int
        Number of samples to generate
    n_machines : int
        Number of unique machines
    random_state : int
        Random seed for reproducibility
    
    Returns:
    --------
    pd.DataFrame
        Generated sensor data
    """
    np.random.seed(random_state)
    
    # Machine IDs
    machine_ids = np.random.choice(range(1, n_machines + 1), n_samples)
    
    # Base operating conditions
    base_temp = np.random.normal(65, 10, n_samples)  # Temperature in Celsius
    base_vibration = np.random.normal(0.5, 0.15, n_samples)  # Vibration in mm/s
    base_pressure = np.random.normal(100, 15, n_samples)  # Pressure in PSI
    base_rpm = np.random.normal(3000, 500, n_samples)  # Rotation speed
    base_voltage = np.random.normal(220, 20, n_samples)  # Voltage
    base_current = np.random.normal(15, 3, n_samples)  # Current in Amps
    base_oil_quality = np.random.normal(95, 5, n_samples)  # Oil quality index
    base_operating_time = np.random.exponential(500, n_samples)  # Hours
    
    # Create feature matrix
    data = pd.DataFrame({
        'machine_id': machine_ids,
        'temperature': base_temp,
        'vibration': base_vibration,
        'pressure': base_pressure,
        'rpm': base_rpm,
        'voltage': base_voltage,
        'current': base_current,
        'oil_quality': base_oil_quality,
        'operating_time': base_operating_time
    })
    
    # Add failure patterns based on degradation
    failure_probs = np.zeros(n_samples)
    
    for i in range(n_samples):
        # Calculate degradation factor based on operating time
        time_factor = min(data.loc[i, 'operating_time'] / 1000, 1)
        
        # Add noise and degradation to sensors
        data.loc[i, 'temperature'] += time_factor * np.random.normal(20, 5)
        data.loc[i, 'vibration'] += time_factor * np.random.normal(0.5, 0.1)
        data.loc[i, 'pressure'] += time_factor * np.random.normal(-10, 3)
        data.loc[i, 'rpm'] += time_factor * np.random.normal(-200, 50)
        data.loc[i, 'current'] += time_factor * np.random.normal(3, 0.5)
        data.loc[i, 'oil_quality'] -= time_factor * np.random.normal(15, 3)
        
        # Calculate failure probability
        failure_probs[i] = (
            0.1 * time_factor +
            0.15 * (data.loc[i, 'temperature'] > 85) +
            0.2 * (data.loc[i, 'vibration'] > 0.8) +
            0.1 * (data.loc[i, 'oil_quality'] < 80) +
            0.15 * (data.loc[i, 'current'] > 18)
        )
    
    # Generate failure labels
    data['failure_probability'] = failure_probs+
    data['failure'] = (np.random.random(n_samples) < failure_probs).astype(int)
    
    # Calculate Remaining Useful Life (RUL) - days until failure
    # Higher failure probability = lower RUL
    data['rul'] = np.where(
        data['failure'] == 1,
        np.random.exponential(30, n_samples),  # Will fail soon
        np.random.exponential(200, n_samples) + 50  # Will last longer
    )
    
    # Add some realistic noise and correlations
    data['temperature'] = data['temperature'].clip(30, 120)
    data['vibration'] = data['vibration'].clip(0.1, 2.0)
    data['pressure'] = data['pressure'].clip(50, 150)
    data['rpm'] = data['rpm'].clip(1000, 5000)
    data['oil_quality'] = data['oil_quality'].clip(50, 100)
    data['rul'] = data['rul'].clip(1, 365)
    
    # Add derived features
    data['power'] = data['voltage'] * data['current']  # Power consumption
    data['temp_rise_rate'] = np.random.normal(0.5, 0.2, n_samples)  # Temperature rise rate
    data['efficiency'] = (data['rpm'] * data['pressure']) / (data['power'] + 1)  # Efficiency metric
    
    # Shuffle the data
    data = data.sample(frac=1, random_state=random_state).reset_index(drop=True)
    
    return data


def save_data(data, output_dir='data'):
    """Save the generated data to CSV files"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Split into train and test sets (80/20)
    train_size = int(len(data) * 0.8)
    train_data = data[:train_size]
    test_data = data[train_size:]
    
    # Save to CSV
    train_data.to_csv(f'{output_dir}/train.csv', index=False)
    test_data.to_csv(f'{output_dir}/test.csv', index=False)
    
    print(f"Training samples: {len(train_data)}")
    print(f"Test samples: {len(test_data)}")
    print(f"Failure rate (train): {train_data['failure'].mean():.2%}")
    print(f"Failure rate (test): {test_data['failure'].mean():.2%}")
    
    return train_data, test_data


def main():
    """Main function to generate and save data"""
    print("Generating synthetic sensor data for predictive maintenance...")
    
    # Define output directory
    output_dir = 'C:/Users/chgan/Desktop/predictive_maintenance/data'
    
    # Generate data
    data = generate_sensor_data(n_samples=10000, n_machines=100, random_state=42)
    
    # Display data info
    print("\nDataset Shape:", data.shape)
    print("\nColumn Types:")
    print(data.dtypes)
    print("\nFirst 5 rows:")
    print(data.head())
    print("\nStatistics:")
    print(data.describe())
    
    # Save data
    train_data, test_data = save_data(data, output_dir)
    
    print("\nData generation complete!")
    print(f"Files saved to '{output_dir}/' directory")


if __name__ == "__main__":
    main()
