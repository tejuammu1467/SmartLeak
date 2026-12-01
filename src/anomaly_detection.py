"""
Module 6: Anomaly Detection
File: src/anomaly_detection.py

Description:
------------
Extracts and analyzes DBSCAN noise points (label == -1).
- Separates candidate anomalies from dense normal operational clusters.
- Profiles pressure and water-flow deviations of anomalous records against normal baseline.
- Compares anomaly frequencies across dataset sources (CleanData vs LeakEvents 1, 2, 3).
- Important ML Notice: Noise points in DBSCAN are candidate anomalies that warrant
  investigation; domain physical context is needed to confirm true hydraulic leakage.
"""

import os
import numpy as np
import pandas as pd
from typing import Tuple, Dict

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

def extract_anomalies(
    df_clean: pd.DataFrame,
    cluster_labels: np.ndarray
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Splits records into:
    - normal_records (cluster_labels >= 0)
    - candidate_anomalies (cluster_labels == -1)
    """
    df_tagged = df_clean.copy()
    df_tagged["DBSCAN_Cluster"] = cluster_labels
    df_tagged["Is_Candidate_Anomaly"] = (cluster_labels == -1).astype(int)
    
    normal_df = df_tagged[df_tagged["Is_Candidate_Anomaly"] == 0].reset_index(drop=True)
    anomalies_df = df_tagged[df_tagged["Is_Candidate_Anomaly"] == 1].reset_index(drop=True)
    
    return normal_df, anomalies_df

def analyze_anomaly_patterns(
    normal_df: pd.DataFrame,
    anomalies_df: pd.DataFrame,
    features: list
) -> pd.DataFrame:
    """
    Computes baseline normal statistics vs candidate anomaly statistics.
    Calculates percentage deviation and z-score shifts.
    """
    print("=" * 60)
    print("MODULE 6: ANOMALY PATTERN ANALYSIS")
    print("=" * 60)
    print(f"Total Normal Observations:    {len(normal_df):,}")
    print(f"Total Candidate Anomalies:    {len(anomalies_df):,}")
    print(f"Anomaly Ratio:                {len(anomalies_df)/ (len(normal_df) + len(anomalies_df)) * 100:.2f}%")
    print("-" * 60)
    
    comparison = []
    for f in features:
        norm_mean = normal_df[f].mean()
        norm_std = normal_df[f].std()
        anom_mean = anomalies_df[f].mean()
        diff = anom_mean - norm_mean
        pct_diff = (diff / norm_mean) * 100 if norm_mean != 0 else np.nan
        z_shift = diff / norm_std if norm_std != 0 else np.nan
        
        comparison.append({
            "Sensor_Feature": f,
            "Normal_Mean": round(norm_mean, 4),
            "Normal_Std": round(norm_std, 4),
            "Anomaly_Mean": round(anom_mean, 4),
            "Absolute_Diff": round(diff, 4),
            "Pct_Change_%": round(pct_diff, 2),
            "Z_Score_Shift": round(z_shift, 2)
        })
        
    comp_df = pd.DataFrame(comparison)
    print("Sensor Behaviour: Normal vs Candidate Anomaly:")
    print(comp_df.to_string(index=False))
    
    # Save comparison to results
    out_path = os.path.join(RESULTS_DIR, "anomaly_vs_normal_sensor_stats.csv")
    comp_df.to_csv(out_path, index=False)
    print(f"\nSaved sensor profile to: {out_path}")
    print("=" * 60)
    
    return comp_df

def analyze_anomalies_by_source(anomalies_df: pd.DataFrame, full_df: pd.DataFrame) -> pd.DataFrame:
    """Breakdown of how many candidate anomalies fall into each dataset source."""
    breakdown = []
    for src in full_df["Source"].unique():
        total_in_src = len(full_df[full_df["Source"] == src])
        anom_in_src = len(anomalies_df[anomalies_df["Source"] == src])
        ratio = (anom_in_src / total_in_src) * 100 if total_in_src > 0 else 0
        breakdown.append({
            "Source_Dataset": src,
            "Total_Readings": total_in_src,
            "Candidate_Anomalies": anom_in_src,
            "Anomaly_Rate_%": round(ratio, 2)
        })
    df_src = pd.DataFrame(breakdown)
    print("\nSource Dataset Anomaly Breakdown:")
    print(df_src.to_string(index=False))
    
    out_path = os.path.join(RESULTS_DIR, "source_dataset_anomaly_breakdown.csv")
    df_src.to_csv(out_path, index=False)
    print(f"Saved source breakdown to: {out_path}")
    return df_src

if __name__ == "__main__":
    from data_loader import load_and_combine_data
    from preprocessing import preprocess_sensor_data, CORE_FEATURES
    from feature_scaling import scale_features
    from dbscan_model import run_dbscan
    
    raw = load_and_combine_data()
    X, y, df_clean, _ = preprocess_sensor_data(raw)
    X_scaled, _, _ = scale_features(X)
    
    # Use selected optimal parameters
    _, labels = run_dbscan(X_scaled, eps=0.3, min_samples=30)
    norm_df, anom_df = extract_anomalies(df_clean, labels)
    analyze_anomaly_patterns(norm_df, anom_df, CORE_FEATURES)
    analyze_anomalies_by_source(anom_df, df_clean)
