"""
Module 8: Model Evaluation
File: src/evaluation.py

Description:
------------
Evaluates unsupervised DBSCAN anomaly detection against ground-truth labels.
Key ML Distinction:
- DBSCAN is completely unsupervised (it never saw the 'Labels' column during training).
- Clustering Evaluation (Silhouette score, Davies-Bouldin) assesses geometric density.
- Anomaly Detection Evaluation (Precision, Recall, F1-Score, Confusion Matrix) assesses
  how well unsupervised density noise aligns with physical leakage ground-truth.
Generates metrics table, classification report, and confusion matrix visual.
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
    classification_report
)
from typing import Dict, Tuple

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

def evaluate_model_performance(
    y_true: pd.Series,
    cluster_labels: np.ndarray,
    output_dir: str = RESULTS_DIR
) -> Tuple[Dict, np.ndarray]:
    """
    Computes rigorous classification metrics comparing DBSCAN noise predictions
    (noise = 1, core cluster = 0) to true leakage labels (0 = Normal, 1 = Leak).
    """
    print("=" * 60)
    print("MODULE 8: MODEL EVALUATION & ANOMALY VERIFICATION")
    print("=" * 60)
    
    # Map DBSCAN labels: -1 (noise) -> 1 (Candidate Anomaly), >=0 -> 0 (Normal)
    y_pred = (cluster_labels == -1).astype(int)
    
    # Calculate Metrics
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    
    # True Negatives, False Positives, False Negatives, True Positives
    tn, fp, fn, tp = cm.ravel()
    
    metrics = {
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1_Score": round(f1, 4),
        "True_Negatives (Normal Correctly Clustered)": int(tn),
        "False_Positives (Normal Flagged as Noise)": int(fp),
        "False_Negatives (Leak Missed in Core Clusters)": int(fn),
        "True_Positives (Leak Caught as Noise)": int(tp)
    }
    
    print("EXPERIMENTAL EVALUATION RESULTS:")
    print("-" * 60)
    for k, v in metrics.items():
        print(f"  * {k:<45}: {v}")
    print("-" * 60)
    
    # Print Classification Report
    cr = classification_report(y_true, y_pred, target_names=["Normal (0)", "Leak Event (1)"])
    print("\nDetailed Classification Report:")
    print(cr)
    
    # Save Report to Text
    cr_path = os.path.join(output_dir, "classification_report.txt")
    with open(cr_path, "w") as f:
        f.write("DBSCAN WATER LEAKAGE DETECTION CLASSIFICATION REPORT\n")
        f.write("=" * 60 + "\n\n")
        f.write(cr)
        f.write("\n\nConfusion Matrix:\n")
        f.write(f"TN: {tn} | FP: {fp}\n")
        f.write(f"FN: {fn} | TP: {tp}\n")
    print(f"Saved classification report to: {cr_path}")
    
    # Save Metrics CSV
    metrics_df = pd.DataFrame([metrics])
    m_csv = os.path.join(output_dir, "model_evaluation_metrics.csv")
    metrics_df.to_csv(m_csv, index=False)
    print(f"Saved evaluation metrics to: {m_csv}")
    
    # Plot Confusion Matrix
    plot_confusion_matrix(cm, output_dir)
    print("=" * 60)
    
    return metrics, cm

def plot_confusion_matrix(cm: np.ndarray, output_dir: str = RESULTS_DIR):
    """Draws and saves a confusion matrix heatmap."""
    plt.figure(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Normal (0)", "Leak (1)"],
        yticklabels=["Normal (0)", "Leak (1)"]
    )
    plt.title("DBSCAN Anomaly Detection Confusion Matrix", fontsize=13, fontweight="bold")
    plt.xlabel("Predicted Status (0=Cluster, 1=Noise/Anomaly)", fontsize=11)
    plt.ylabel("Actual Label (0=Normal, 1=Leak)", fontsize=11)
    plt.tight_layout()
    cm_path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print(f"Saved Confusion Matrix plot to: {cm_path}")

if __name__ == "__main__":
    from data_loader import load_and_combine_data
    from preprocessing import preprocess_sensor_data
    from feature_scaling import scale_features
    from dbscan_model import run_dbscan
    
    raw = load_and_combine_data()
    X, y, _, _ = preprocess_sensor_data(raw)
    X_scaled, _, _ = scale_features(X)
    
    _, labels = run_dbscan(X_scaled, eps=0.3, min_samples=30)
    evaluate_model_performance(y, labels)
