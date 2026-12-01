"""
Module 7: Leakage Zone Analysis
File: src/leakage_zone.py

Description:
------------
Maps sensor readings to monitoring stations / network zones:
- Zone 1 (Station 1): Pressure 1 Out & Water Flow 1 (Primary Pumping Station / Main Outflow)
- Zone 2 (Station 2): Pressure 2 Out & Water Flow 2 (Distribution Zone 2 Outflow)
- Zone 3 (Station 3): Pressure 3 In & Water Flow 3 (District Metered Area 3 Inflow)
- Zone 4 (Station 4): Pressure 4 In & Water Flow 4 (District Metered Area 4 Inflow)

Calculates station-wise anomaly intensity (Z-score deviation).
Identifies which monitoring zone repeatedly shows the strongest abnormal signature
during leakage events.
"""

import os
import numpy as np
import pandas as pd
from typing import Dict, Tuple

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

ZONE_MAPPING = {
    "Zone 1 (Pumping Station 1)": {
        "pressure": "Pressure 1 Out",
        "flow": "Water Flow 1",
        "description": "Main Supply Outflow & Header Pressure"
    },
    "Zone 2 (Distribution Area 2)": {
        "pressure": "Pressure 2 Out",
        "flow": "Water Flow 2",
        "description": "Secondary Sub-Network Outflow"
    },
    "Zone 3 (DMA Inflow 3)": {
        "pressure": "Pressure 3 In",
        "flow": "Water Flow 3",
        "description": "District Metered Area 3 Inlet Boundary"
    },
    "Zone 4 (DMA Inflow 4)": {
        "pressure": "Pressure 4 In",
        "flow": "Water Flow 4",
        "description": "District Metered Area 4 Inlet Boundary"
    }
}

def compute_zone_anomaly_scores(
    df_clean: pd.DataFrame,
    cluster_labels: np.ndarray
) -> pd.DataFrame:
    """
    Computes station-level anomaly contributions for each candidate anomaly.
    Uses Z-score deviations from the normal cluster mean.
    """
    print("=" * 60)
    print("MODULE 7: LEAKAGE ZONE & SENSOR MONITORING ANALYSIS")
    print("=" * 60)
    
    df_work = df_clean.copy()
    df_work["DBSCAN_Cluster"] = cluster_labels
    df_work["Is_Candidate_Anomaly"] = (cluster_labels == -1).astype(int)
    
    # Normal baseline stats
    normal_subset = df_work[df_work["Is_Candidate_Anomaly"] == 0]
    
    zone_results = []
    
    for zone_name, conf in ZONE_MAPPING.items():
        p_col = conf["pressure"]
        f_col = conf["flow"]
        
        p_mean, p_std = normal_subset[p_col].mean(), normal_subset[p_col].std()
        f_mean, f_std = normal_subset[f_col].mean(), normal_subset[f_col].std()
        
        # Calculate z-scores across the full dataset
        p_z = np.abs((df_work[p_col] - p_mean) / (p_std + 1e-7))
        f_z = np.abs((df_work[f_col] - f_mean) / (f_std + 1e-7))
        
        # Combined zone deviation index (RMS of pressure and flow z-scores)
        zone_z = np.sqrt(0.5 * (p_z**2 + f_z**2))
        df_work[f"{zone_name}_Anomaly_Score"] = zone_z
        
        # Candidate anomalies that exhibit high z-score (> 2.0 std deviations)
        anomalies_only = df_work[df_work["Is_Candidate_Anomaly"] == 1]
        high_dev_count = (anomalies_only[f"{zone_name}_Anomaly_Score"] > 2.0).sum()
        mean_dev = anomalies_only[f"{zone_name}_Anomaly_Score"].mean()
        
        zone_results.append({
            "Monitoring_Zone": zone_name,
            "Pressure_Sensor": p_col,
            "Flow_Sensor": f_col,
            "Description": conf["description"],
            "Mean_Anomaly_Intensity": round(mean_dev, 2) if not np.isnan(mean_dev) else 0.0,
            "Severe_Deviations_Count": int(high_dev_count)
        })
        
    summary_df = pd.DataFrame(zone_results).sort_values(by="Mean_Anomaly_Intensity", ascending=False)
    print("Candidate Leakage Zone Vulnerability Ranking:")
    print(summary_df.to_string(index=False))
    
    out_path = os.path.join(RESULTS_DIR, "suspected_leakage_zones_summary.csv")
    summary_df.to_csv(out_path, index=False)
    print(f"\nSaved zone summary to: {out_path}")
    print("=" * 60)
    
    return summary_df

def get_event_wise_zone_attribution(df_clean: pd.DataFrame, cluster_labels: np.ndarray) -> pd.DataFrame:
    """Breakdown of which zone exhibits highest anomaly score per LeakEvent file."""
    df_work = df_clean.copy()
    df_work["Is_Candidate_Anomaly"] = (cluster_labels == -1).astype(int)
    
    event_records = []
    events = [s for s in df_work["Source"].unique() if "Leak" in s]
    
    for event in events:
        sub = df_work[(df_work["Source"] == event) & (df_work["Is_Candidate_Anomaly"] == 1)]
        if len(sub) == 0:
            continue
            
        # Determine average z-score per zone
        zone_scores = {}
        for zone_name, conf in ZONE_MAPPING.items():
            p_mean = df_work[df_work["Is_Candidate_Anomaly"] == 0][conf["pressure"]].mean()
            p_std = df_work[df_work["Is_Candidate_Anomaly"] == 0][conf["pressure"]].std()
            f_mean = df_work[df_work["Is_Candidate_Anomaly"] == 0][conf["flow"]].mean()
            f_std = df_work[df_work["Is_Candidate_Anomaly"] == 0][conf["flow"]].std()
            
            pz = np.abs((sub[conf["pressure"]] - p_mean) / (p_std + 1e-7))
            fz = np.abs((sub[conf["flow"]] - f_mean) / (f_std + 1e-7))
            zone_scores[zone_name] = float(np.sqrt(0.5 * (pz**2 + fz**2)).mean())
            
        top_zone = max(zone_scores, key=zone_scores.get)
        event_records.append({
            "Leak_Event": event,
            "Anomalies_Detected": len(sub),
            "Most_Affected_Zone": top_zone,
            "Zone_Anomaly_Score": round(zone_scores[top_zone], 2)
        })
        
    event_df = pd.DataFrame(event_records)
    print("\nEvent-wise Suspected Leakage Zone Attribution:")
    print(event_df.to_string(index=False))
    
    out_path = os.path.join(RESULTS_DIR, "event_wise_zone_attribution.csv")
    event_df.to_csv(out_path, index=False)
    return event_df

if __name__ == "__main__":
    from data_loader import load_and_combine_data
    from preprocessing import preprocess_sensor_data
    from feature_scaling import scale_features
    from dbscan_model import run_dbscan
    
    raw = load_and_combine_data()
    X, y, df_clean, _ = preprocess_sensor_data(raw)
    X_scaled, _, _ = scale_features(X)
    
    _, labels = run_dbscan(X_scaled, eps=0.3, min_samples=30)
    compute_zone_anomaly_scores(df_clean, labels)
    get_event_wise_zone_attribution(df_clean, labels)
