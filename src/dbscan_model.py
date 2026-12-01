"""
Module 5: DBSCAN Implementation & Parameter Experimentation
File: src/dbscan_model.py

Description:
------------
Systematically tests multiple combinations of:
- eps (Epsilon radius): Distance threshold for neighborhood
- min_samples (MinPts): Minimum density points required to form a core cluster

Compares clustering results across:
- Number of discovered clusters
- Number and percentage of noise points (-1)
- Silhouette Score (geometric clustering compactness)
- F1-Score, Precision, and Recall against ground-truth Labels
Saves the full comparison table and generates tuning plots.
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score, precision_score, recall_score, f1_score
from typing import Tuple, List, Dict

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

def run_dbscan(X_scaled: np.ndarray, eps: float, min_samples: int) -> Tuple[DBSCAN, np.ndarray]:
    """Fits DBSCAN with specific eps and min_samples."""
    model = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1)
    labels = model.fit_predict(X_scaled)
    return model, labels

def evaluate_dbscan_clustering(
    X_scaled: np.ndarray,
    cluster_labels: np.ndarray,
    y_true: pd.Series = None,
    sample_for_silhouette: int = 5000
) -> Dict:
    """
    Computes both unsupervised (silhouette) and supervised (anomaly matching) metrics.
    In DBSCAN anomaly detection:
      - Noise points (label -1) represent candidate anomalies (mapped to 1)
      - Clustered points (labels >= 0) represent normal operation (mapped to 0)
    """
    n_total = len(cluster_labels)
    unique_labels = set(cluster_labels)
    n_clusters = len(unique_labels - {-1})
    n_noise = int(np.sum(cluster_labels == -1))
    noise_ratio = float(n_noise / n_total)
    
    # Calculate Silhouette Score if more than 1 cluster exists (and not everything is noise)
    sil_score = np.nan
    if n_clusters >= 2 and n_noise < n_total - 10:
        try:
            # Subsample for efficient and stable silhouette computation
            if n_total > sample_for_silhouette:
                idx = np.random.RandomState(42).choice(n_total, sample_for_silhouette, replace=False)
                # Exclude noise points from silhouette or evaluate on filtered
                valid_mask = cluster_labels[idx] != -1
                if len(set(cluster_labels[idx][valid_mask])) >= 2:
                    sil_score = silhouette_score(X_scaled[idx][valid_mask], cluster_labels[idx][valid_mask])
            else:
                valid_mask = cluster_labels != -1
                if len(set(cluster_labels[valid_mask])) >= 2:
                    sil_score = silhouette_score(X_scaled[valid_mask], cluster_labels[valid_mask])
        except Exception:
            sil_score = np.nan
            
    # Supervised anomaly metrics against ground truth
    prec, rec, f1 = np.nan, np.nan, np.nan
    if y_true is not None:
        # Mapping: noise (-1) is candidate anomaly (1); regular clusters (>=0) are normal (0)
        y_pred = (cluster_labels == -1).astype(int)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        
    return {
        "n_clusters": n_clusters,
        "n_noise": n_noise,
        "noise_ratio": round(noise_ratio * 100, 2),
        "silhouette_score": round(sil_score, 4) if not np.isnan(sil_score) else None,
        "precision": round(prec, 4) if not np.isnan(prec) else None,
        "recall": round(rec, 4) if not np.isnan(rec) else None,
        "f1_score": round(f1, 4) if not np.isnan(f1) else None
    }

def systematic_dbscan_grid_search(
    X_scaled: np.ndarray,
    y_true: pd.Series,
    eps_values: List[float] = [0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.8],
    min_samples_values: List[int] = [5, 10, 15, 20, 30]
) -> pd.DataFrame:
    """
    Performs grid search across epsilon and min_samples.
    Returns comparison DataFrame sorted by F1-Score.
    """
    print("=" * 60)
    print("MODULE 5: SYSTEMATIC DBSCAN PARAMETER EXPERIMENTATION")
    print("=" * 60)
    print(f"Testing {len(eps_values)} eps values: {eps_values}")
    print(f"Testing {len(min_samples_values)} min_samples: {min_samples_values}")
    print(f"Total parameter combinations: {len(eps_values) * len(min_samples_values)}")
    print("-" * 60)
    
    results = []
    
    for eps in eps_values:
        for min_samples in min_samples_values:
            model, labels = run_dbscan(X_scaled, eps, min_samples)
            metrics = evaluate_dbscan_clustering(X_scaled, labels, y_true)
            
            res_row = {
                "eps": eps,
                "min_samples": min_samples,
                "Clusters": metrics["n_clusters"],
                "Noise_Points": metrics["n_noise"],
                "Noise_Pct": metrics["noise_ratio"],
                "Silhouette": metrics["silhouette_score"],
                "Precision": metrics["precision"],
                "Recall": metrics["recall"],
                "F1_Score": metrics["f1_score"]
            }
            results.append(res_row)
            print(f"eps={eps:4.1f} | min_samples={min_samples:2d} | Clusters={metrics['n_clusters']:2d} | "
                  f"Noise={metrics['n_noise']:4d} ({metrics['noise_ratio']:5.1f}%) | "
                  f"Prec={metrics['precision']} | Rec={metrics['recall']} | F1={metrics['f1_score']}")
            
    df_results = pd.DataFrame(results)
    
    # Save results to CSV
    csv_path = os.path.join(RESULTS_DIR, "dbscan_parameter_experiments.csv")
    df_results.to_csv(csv_path, index=False)
    print(f"\nExperimentation results saved to: {csv_path}")
    
    # Plot Tuning Heatmap / Curve
    plot_parameter_tuning(df_results)
    
    # Identify best parameter combination based on F1-Score
    best_row = df_results.sort_values(by=["F1_Score", "Recall"], ascending=False).iloc[0]
    print("-" * 60)
    print("OPTIMAL DBSCAN PARAMETERS SELECTED:")
    print(f"  * Epsilon (eps):        {best_row['eps']}")
    print(f"  * Min Samples (minPts): {int(best_row['min_samples'])}")
    print(f"  * Clusters Found:       {int(best_row['Clusters'])}")
    print(f"  * Noise Points:         {int(best_row['Noise_Points'])} ({best_row['Noise_Pct']}%)")
    print(f"  * Best F1-Score:        {best_row['F1_Score']}")
    print(f"  * Precision:            {best_row['Precision']}")
    print(f"  * Recall:               {best_row['Recall']}")
    print("=" * 60)
    
    return df_results

def plot_parameter_tuning(df_results: pd.DataFrame, output_dir: str = RESULTS_DIR):
    """Generates visual comparison curves of F1-Score vs. Epsilon across MinSamples."""
    plt.figure(figsize=(10, 6))
    for min_samples in sorted(df_results["min_samples"].unique()):
        subset = df_results[df_results["min_samples"] == min_samples]
        plt.plot(subset["eps"], subset["F1_Score"], marker="o", label=f"min_samples={min_samples}", linewidth=2)
        
    plt.title("DBSCAN Systematic Parameter Tuning: F1-Score vs. Epsilon (eps)", fontsize=13, fontweight="bold")
    plt.xlabel("Epsilon Radius (eps)", fontsize=11)
    plt.ylabel("F1-Score (Anomaly Detection)", fontsize=11)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.legend(title="Min Samples")
    plt.tight_layout()
    chart_path = os.path.join(output_dir, "dbscan_parameter_tuning.png")
    plt.savefig(chart_path, dpi=300)
    plt.close()
    print(f"Tuning curve chart saved to: {chart_path}")

if __name__ == "__main__":
    from data_loader import load_and_combine_data
    from preprocessing import preprocess_sensor_data
    from feature_scaling import scale_features
    
    raw = load_and_combine_data()
    X, y, _, _ = preprocess_sensor_data(raw)
    X_scaled, _, _ = scale_features(X)
    
    results_df = systematic_dbscan_grid_search(X_scaled, y)
