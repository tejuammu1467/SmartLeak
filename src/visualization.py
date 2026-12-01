"""
Module 9: Comprehensive Visualization Module
File: src/visualization.py

Description:
------------
Generates all remaining required visualizations:
1. DBSCAN Cluster Projection in 2D Space (via PCA dimensionality reduction)
2. Normal vs. Candidate Anomalies Sensor Comparison
3. Sensor-Wise Anomaly Rates (Bar Chart)
4. Leakage-Event Cross-Dataset Comparison Plot
All figures are exported at 300 DPI to the 'results/' directory.
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from typing import Optional

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

sns.set_theme(style="whitegrid")

def plot_dbscan_clusters_2d(
    X_scaled: np.ndarray,
    cluster_labels: np.ndarray,
    output_dir: str = RESULTS_DIR
):
    """
    Projects 8-dimensional sensor space into 2D using PCA
    and highlights core clusters vs noise anomalies (-1).
    """
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    var_exp = pca.explained_variance_ratio_.sum() * 100
    
    df_plot = pd.DataFrame({
        "PCA_1": X_pca[:, 0],
        "PCA_2": X_pca[:, 1],
        "Cluster": cluster_labels,
        "Type": ["Noise (Anomaly -1)" if c == -1 else f"Cluster {c}" for c in cluster_labels]
    })
    
    plt.figure(figsize=(10, 8))
    # Plot normal clusters
    clusters_only = df_plot[df_plot["Cluster"] != -1]
    sns.scatterplot(
        data=clusters_only,
        x="PCA_1",
        y="PCA_2",
        hue="Cluster",
        palette="viridis",
        alpha=0.4,
        s=20,
        legend=False
    )
    # Highlight noise / anomalies in bright red on top
    noise_only = df_plot[df_plot["Cluster"] == -1]
    plt.scatter(
        noise_only["PCA_1"],
        noise_only["PCA_2"],
        c="red",
        label=f"Noise / Anomaly (-1) [n={len(noise_only):,}]",
        s=30,
        alpha=0.8,
        marker="x"
    )
    
    plt.title(f"DBSCAN Clustering Projection (PCA 2D - {var_exp:.1f}% Variance Explained)", fontsize=13, fontweight="bold")
    plt.xlabel(f"Principal Component 1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    plt.ylabel(f"Principal Component 2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    plt.legend(loc="upper right", frameon=True)
    plt.tight_layout()
    
    out_path = os.path.join(output_dir, "dbscan_clusters_2d_pca.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")

def plot_sensor_wise_anomaly_rates(
    df_clean: pd.DataFrame,
    cluster_labels: np.ndarray,
    output_dir: str = RESULTS_DIR
):
    """Plots sensor-wise anomaly rates across pressure and water flow sensors."""
    from leakage_zone import ZONE_MAPPING
    
    df_work = df_clean.copy()
    df_work["Is_Candidate_Anomaly"] = (cluster_labels == -1).astype(int)
    normal_subset = df_work[df_work["Is_Candidate_Anomaly"] == 0]
    anom_subset = df_work[df_work["Is_Candidate_Anomaly"] == 1]
    
    sensors = [
        "Pressure 1 Out", "Pressure 2 Out", "Pressure 3 In", "Pressure 4 In",
        "Water Flow 1", "Water Flow 2", "Water Flow 3", "Water Flow 4"
    ]
    
    z_shifts = []
    for s in sensors:
        std = normal_subset[s].std() + 1e-7
        shift = abs(anom_subset[s].mean() - normal_subset[s].mean()) / std
        z_shifts.append(shift)
        
    df_bar = pd.DataFrame({"Sensor": sensors, "Deviation_Intensity_Z": z_shifts}).sort_values(
        by="Deviation_Intensity_Z", ascending=True
    )
    
    plt.figure(figsize=(10, 6))
    colors = ["#e41a1c" if "Pressure" in s else "#377eb8" for s in df_bar["Sensor"]]
    bars = plt.barh(df_bar["Sensor"], df_bar["Deviation_Intensity_Z"], color=colors, edgecolor="black", alpha=0.85)
    plt.title("Sensor-Wise Anomaly Deviation Intensity (Standard Deviations)", fontsize=13, fontweight="bold")
    plt.xlabel("Absolute Deviation (Z-Score from Normal Mean)", fontsize=11)
    
    for bar in bars:
        w = bar.get_width()
        plt.text(w + 0.05, bar.get_y() + bar.get_height()/2, f"{w:.2f}", va="center", fontsize=10, fontweight="bold")
        
    plt.tight_layout()
    out_path = os.path.join(output_dir, "sensor_wise_anomaly_intensity.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")

def plot_event_comparison(
    df_clean: pd.DataFrame,
    cluster_labels: np.ndarray,
    output_dir: str = RESULTS_DIR
):
    """Plots anomaly distribution across dataset sources."""
    df_work = df_clean.copy()
    df_work["Is_Candidate_Anomaly"] = (cluster_labels == -1).astype(int)
    
    counts = df_work.groupby(["Source", "Is_Candidate_Anomaly"]).size().unstack(fill_value=0)
    counts.columns = ["Normal (Clustered)", "Candidate Anomaly (Noise)"]
    
    # Calculate percentage
    pcts = counts.div(counts.sum(axis=1), axis=0) * 100
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Absolute counts
    counts.plot(kind="bar", stacked=True, ax=ax1, color=["#4daf4a", "#e41a1c"], edgecolor="black")
    ax1.set_title("Total Observations by Source (Count)", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Number of Records")
    ax1.set_xlabel("Dataset Source")
    ax1.tick_params(axis="x", rotation=25)
    
    # Percentages
    pcts.plot(kind="bar", stacked=True, ax=ax2, color=["#4daf4a", "#e41a1c"], edgecolor="black")
    ax2.set_title("Observation Breakdown by Source (Percentage %)", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Percentage (%)")
    ax2.set_xlabel("Dataset Source")
    ax2.tick_params(axis="x", rotation=25)
    
    plt.suptitle("Dataset Source Comparison: Normal vs Candidate Anomalies", fontsize=14, fontweight="bold")
    plt.tight_layout()
    out_path = os.path.join(output_dir, "event_source_comparison.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")

def run_all_visualizations(
    df_clean: pd.DataFrame,
    X_scaled: np.ndarray,
    cluster_labels: np.ndarray,
    output_dir: str = RESULTS_DIR
):
    """Generates all comprehensive diagnostic visualization plots."""
    print("=" * 60)
    print("MODULE 9: COMPREHENSIVE VISUALIZATION GENERATION")
    print("=" * 60)
    plot_dbscan_clusters_2d(X_scaled, cluster_labels, output_dir)
    plot_sensor_wise_anomaly_rates(df_clean, cluster_labels, output_dir)
    plot_event_comparison(df_clean, cluster_labels, output_dir)
    print("All visualizations saved successfully!")
    print("=" * 60)

if __name__ == "__main__":
    from data_loader import load_and_combine_data
    from preprocessing import preprocess_sensor_data
    from feature_scaling import scale_features
    from dbscan_model import run_dbscan
    
    raw = load_and_combine_data()
    X, y, df_clean, _ = preprocess_sensor_data(raw)
    X_scaled, _, _ = scale_features(X)
    
    _, labels = run_dbscan(X_scaled, eps=0.3, min_samples=30)
    run_all_visualizations(df_clean, X_scaled, labels)
