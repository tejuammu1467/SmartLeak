"""
Module 2: Data Preprocessing
File: src/preprocessing.py

Description:
------------
Preprocesses the combined sensor dataset:
- Checks and handles missing / null values
- Investigates and removes duplicate records
- Identifies constant (zero-variance) columns
- Extracts pressure and water-flow sensor features for ML
- Preserves Labels and Source separately
- Produces clean numerical feature matrix X and target y
"""

import pandas as pd
import numpy as np
from typing import Tuple, List, Dict

# Feature definitions according to domain physics
PRESSURE_FEATURES = [
    "Pressure 1 Out",
    "Pressure 2 Out",
    "Pressure 3 In",
    "Pressure 4 In"
]

WATER_FLOW_FEATURES = [
    "Water Flow 1",
    "Water Flow 2",
    "Water Flow 3",
    "Water Flow 4"
]

CORE_FEATURES = PRESSURE_FEATURES + WATER_FLOW_FEATURES

def check_missing_values(df: pd.DataFrame) -> pd.Series:
    """Returns missing value count per column."""
    missing = df.isnull().sum()
    total_missing = missing.sum()
    print(f"Total Missing Values in Dataset: {total_missing}")
    if total_missing > 0:
        print(missing[missing > 0])
    return missing

def investigate_duplicates(df: pd.DataFrame, drop: bool = True) -> Tuple[pd.DataFrame, int]:
    """
    Checks for exact duplicate rows.
    If drop is True, removes duplicates while keeping the first occurrence.
    """
    # Exclude metadata 'Source' when checking duplicates across sensor readings
    sensor_cols = [c for c in df.columns if c not in ["Source", "Labels"]]
    dup_count = df.duplicated(subset=sensor_cols).sum()
    print(f"Duplicate Sensor Records Found: {dup_count}")
    
    if drop and dup_count > 0:
        df_cleaned = df.drop_duplicates(subset=sensor_cols, keep="first").reset_index(drop=True)
        print(f"Removed {dup_count} duplicates. New record count: {len(df_cleaned)}")
        return df_cleaned, dup_count
    return df.copy(), dup_count

def find_constant_columns(df: pd.DataFrame) -> List[str]:
    """Identifies columns where all values are identical (variance == 0)."""
    constant_cols = []
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].nunique() <= 1:
            constant_cols.append(col)
    print(f"Constant (Zero-Variance) Columns: {constant_cols}")
    return constant_cols

def preprocess_sensor_data(
    df: pd.DataFrame,
    features: List[str] = CORE_FEATURES,
    drop_duplicates: bool = True
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, Dict]:
    """
    End-to-end preprocessing pipeline.
    
    Returns:
    - X (pd.DataFrame): Clean numerical feature matrix (Pressure + Flow)
    - y (pd.Series): True labels (0 = Normal, 1 = Leak)
    - df_clean (pd.DataFrame): Full cleaned dataframe with all columns and Source
    - stats (Dict): Summary statistics and diagnostics
    """
    print("=" * 60)
    print("MODULE 2: PREPROCESSING DATA")
    print("=" * 60)
    
    # 1. Missing values check
    missing_series = check_missing_values(df)
    
    # 2. Duplicate handling
    df_clean, num_dups = investigate_duplicates(df, drop=drop_duplicates)
    
    # 3. Check constant columns
    const_cols = find_constant_columns(df_clean)
    
    # 4. Feature Selection: Verify required pressure and flow columns exist
    missing_features = [f for f in features if f not in df_clean.columns]
    if missing_features:
        raise ValueError(f"Required features missing from dataset: {missing_features}")
    
    X = df_clean[features].copy()
    y = df_clean["Labels"].copy() if "Labels" in df_clean.columns else None
    
    stats = {
        "initial_rows": len(df),
        "cleaned_rows": len(df_clean),
        "duplicates_removed": num_dups,
        "missing_values": int(missing_series.sum()),
        "constant_columns": const_cols,
        "selected_features": features,
        "labels_distribution": y.value_counts().to_dict() if y is not None else {}
    }
    
    print(f"\nFeature Matrix X shape: {X.shape}")
    if y is not None:
        print(f"Target Labels distribution: {stats['labels_distribution']}")
    print("Preprocessing completed successfully!")
    print("=" * 60)
    
    return X, y, df_clean, stats

if __name__ == "__main__":
    from data_loader import load_and_combine_data
    raw_df = load_and_combine_data()
    X, y, df_clean, stats = preprocess_sensor_data(raw_df)
