"""
Master Pipeline Runner: Water Leakage Detection System
File: run_pipeline.py

Description:
------------
Executes the entire end-to-end Machine Learning pipeline:
- Step 1: Loads CleanData and LeakEvents 1, 2, 3
- Step 2: Preprocesses sensor readings and handles duplicates/constants
- Step 3: Generates EDA distributions and correlation heatmaps
- Step 4: Standardizes features using StandardScaler
- Step 5: Runs systematic DBSCAN parameter search (eps & min_samples)
- Step 6: Extracts candidate anomalies and analyzes physical deviations
- Step 7: Attributes anomalies to monitoring zones and ranks affected areas
- Step 8: Evaluates predictions against ground truth labels
- Step 9: Exports comprehensive visual and tabular results to 'results/'
"""

import os
import sys
import time

# Ensure src is in python path
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(ROOT_DIR, "src")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from data_loader import load_and_combine_data
from preprocessing import preprocess_sensor_data, CORE_FEATURES
from eda import run_eda
from feature_scaling import scale_features
from dbscan_model import systematic_dbscan_grid_search, run_dbscan
from anomaly_detection import extract_anomalies, analyze_anomaly_patterns, analyze_anomalies_by_source
from leakage_zone import compute_zone_anomaly_scores, get_event_wise_zone_attribution
from evaluation import evaluate_model_performance
from visualization import run_all_visualizations

def run_full_project():
    start_time = time.time()
    print("=" * 75)
    print("MUNICIPAL WATER NETWORK LEAKAGE DETECTION SYSTEM (DBSCAN)")
    print("=" * 75)
    print(f"Working Directory: {ROOT_DIR}")
    print(f"Results Directory: {RESULTS_DIR}\n")
    
    # 1. Load Data
    raw_df = load_and_combine_data()
    
    # 2. Preprocess Data
    X, y, df_clean, stats = preprocess_sensor_data(raw_df)
    
    # 3. Exploratory Data Analysis
    run_eda(df_clean, RESULTS_DIR)
    
    # 4. Feature Scaling
    X_scaled, scaler, feature_names = scale_features(X)
    
    # 5. DBSCAN Grid Search & Optimal Parameter Selection
    grid_results = systematic_dbscan_grid_search(X_scaled, y)
    best_params = grid_results.sort_values(by=["F1_Score", "Recall"], ascending=False).iloc[0]
    best_eps = float(best_params["eps"])
    best_min_samples = int(best_params["min_samples"])
    
    # 6. Fit Final Selected Model
    print("\n" + "=" * 75)
    print(f"RUNNING FINAL DBSCAN MODEL WITH OPTIMAL PARAMETERS: eps={best_eps}, min_samples={best_min_samples}")
    print("=" * 75)
    model, final_labels = run_dbscan(X_scaled, eps=best_eps, min_samples=best_min_samples)
    
    # 7. Anomaly Extraction & Pattern Profiling
    normal_df, anom_df = extract_anomalies(df_clean, final_labels)
    pattern_df = analyze_anomaly_patterns(normal_df, anom_df, CORE_FEATURES)
    source_df = analyze_anomalies_by_source(anom_df, df_clean)
    
    # 8. Leakage Zone Attribution
    zone_summary = compute_zone_anomaly_scores(df_clean, final_labels)
    event_attribution = get_event_wise_zone_attribution(df_clean, final_labels)
    
    # 9. Model Evaluation against Ground Truth
    metrics, cm = evaluate_model_performance(y, final_labels, RESULTS_DIR)
    
    # 10. Generate High-Resolution Visualizations
    run_all_visualizations(df_clean, X_scaled, final_labels, RESULTS_DIR)
    
    # 11. Save Full Tagged Dataset
    df_output = df_clean.copy()
    df_output["DBSCAN_Cluster"] = final_labels
    df_output["Candidate_Anomaly"] = (final_labels == -1).astype(int)
    out_csv = os.path.join(RESULTS_DIR, "final_water_network_dbscan_results.csv")
    df_output.to_csv(out_csv, index=False)
    print(f"\nFinal tagged dataset exported to: {out_csv}")
    
    elapsed = time.time() - start_time
    print("\n" + "=" * 75)
    print(f"PIPELINE COMPLETED SUCCESSFULLY IN {elapsed:.2f} SECONDS!")
    print(f"All reports, metrics, and visualization figures saved in: {RESULTS_DIR}")
    print("=" * 75)

if __name__ == "__main__":
    run_full_project()
