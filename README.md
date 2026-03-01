# Predictive Maintenance Model for Industrial Equipment

## Project Overview
This is a machine learning project for predicting equipment failures before they occur. The model analyzes sensor data from industrial machinery to predict when maintenance should be performed.

## Features
- Synthetic industrial sensor data generation
- Binary classification (failure/no-failure prediction)
- Remaining Useful Life (RUL) estimation
- Model training with multiple algorithms
- Comprehensive evaluation metrics
- Real-time prediction capability

## Dataset
The project uses synthetic sensor data including:
- Temperature
- Vibration
- Pressure
- Rotation Speed
- Voltage
- Current
- Oil Quality
- Operating Time

## Installation
```
bash
pip install -r requirements.txt
```

## Usage
```
bash
# Run the full pipeline
python main.py

# Train the model
python train.py

# Evaluate the model
python evaluate.py

# Generate predictions
python predict.py
```

## Model Performance
The model achieves:
- High accuracy in failure prediction
- Good precision and recall balance
- Reliable RUL estimates

## Project Structure
- `data/` - Dataset storage
- `models/` - Trained model files
- `src/` - Source code
  - `data_loader.py` - Data loading utilities
  - `preprocess.py` - Data preprocessing
  - `train.py` - Model training
  - `evaluate.py` - Model evaluation
  - `predict.py` - Making predictions
- `main.py` - Main pipeline script
