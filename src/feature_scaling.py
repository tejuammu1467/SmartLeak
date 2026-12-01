"""
Module 4: Feature Scaling
File: src/feature_scaling.py

Description:
------------
Applies StandardScaler from Scikit-Learn to normalize pressure
and water-flow sensor measurements into zero mean and unit variance.

Why Scaling is Essential for DBSCAN:
- DBSCAN measures Euclidean distances between data points.
- Pressure values (typically 1.0 - 10.0 bar) and flow values (0.1 - 2.0 m3/h)
  operate on entirely different physical units and scales.
- Without standardization, pressure would heavily dominate the distance metric,
  masking critical flow-rate abnormalities.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from typing import Tuple

def scale_features(X: pd.DataFrame) -> Tuple[np.ndarray, StandardScaler, list]:
    """
    Standardizes feature matrix X using StandardScaler:
    z = (x - u) / s
    
    Returns:
    - X_scaled (np.ndarray): Scaled feature matrix
    - scaler (StandardScaler): The fitted scaler object
    - feature_names (list): List of feature column names
    """
    print("=" * 60)
    print("MODULE 4: FEATURE SCALING (StandardScaler)")
    print("=" * 60)
    
    feature_names = list(X.columns)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    print(f"Features scaled: {feature_names}")
    print(f"Original Feature Means: {np.round(X.mean().values, 3)}")
    print(f"Original Feature Stds:  {np.round(X.std().values, 3)}")
    print(f"Scaled Feature Means:   {np.round(X_scaled.mean(axis=0), 3)} (centered at 0)")
    print(f"Scaled Feature Stds:    {np.round(X_scaled.std(axis=0), 3)} (scaled to 1)")
    print(f"Output scaled array shape: {X_scaled.shape}")
    print("Feature scaling completed successfully!")
    print("=" * 60)
    
    return X_scaled, scaler, feature_names

if __name__ == "__main__":
    from data_loader import load_and_combine_data
    from preprocessing import preprocess_sensor_data
    
    raw = load_and_combine_data()
    X, y, _, _ = preprocess_sensor_data(raw)
    X_scaled, scaler, cols = scale_features(X)
