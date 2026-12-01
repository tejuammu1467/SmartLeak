"""
Module 3: Exploratory Data Analysis (EDA)
File: src/eda.py

Description:
------------
Generates exploratory visualizations on real sensor data:
1. Pressure and Water Flow Distributions (Histograms & KDEs)
2. Pressure vs. Water Flow Scatter Plots (Normal vs. Leakage)
3. Sensor Correlation Heatmap
4. Source-wise Sensor Comparison
All figures are saved to the 'results/' directory.
"""

import os
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for script execution
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from typing import Optional

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

sns.set_theme(style="whitegrid")

def plot_distributions(df: pd.DataFrame, output_dir: str = RESULTS_DIR):
    """Plots distributions of all pressure and water flow sensors."""
    pressure_cols = [c for c in df.columns if "Pressure" in c]
    flow_cols = [c for c in df.columns if "Water Flow" in c]
    
    # 1. Pressure Distributions
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    for i, col in enumerate(pressure_cols):
        sns.histplot(df[col], kde=True, ax=axes[i], color="#1f77b4", bins=40)
        axes[i].set_title(f"Distribution: {col}", fontsize=12, fontweight="bold")
        axes[i].set_xlabel("Pressure (bar / psi)")
        axes[i].set_ylabel("Frequency")
    plt.tight_layout()
    p_path = os.path.join(output_dir, "eda_pressure_distributions.png")
    plt.savefig(p_path, dpi=300)
    plt.close()
    print(f"Saved: {p_path}")

    # 2. Flow Distributions
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    for i, col in enumerate(flow_cols):
        sns.histplot(df[col], kde=True, ax=axes[i], color="#2ca02c", bins=40)
        axes[i].set_title(f"Distribution: {col}", fontsize=12, fontweight="bold")
        axes[i].set_xlabel("Flow Rate (m3/h or L/s)")
        axes[i].set_ylabel("Frequency")
    plt.tight_layout()
    f_path = os.path.join(output_dir, "eda_flow_distributions.png")
    plt.savefig(f_path, dpi=300)
    plt.close()
    print(f"Saved: {f_path}")

def plot_pressure_vs_flow(df: pd.DataFrame, output_dir: str = RESULTS_DIR):
    """
    Plots pressure vs. flow relationships color-coded by True Labels (0=Normal, 1=Leak).
    Shows how pressure drops and flow anomalies manifest during leaks.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    axes = axes.flatten()
    
    pairs = [
        ("Pressure 1 Out", "Water Flow 1"),
        ("Pressure 2 Out", "Water Flow 2"),
        ("Pressure 3 In", "Water Flow 3"),
        ("Pressure 4 In", "Water Flow 4")
    ]
    
    label_map = {0: "Normal (0)", 1: "Leak Event (1)"}
    df_plot = df.copy()
    if "Labels" in df_plot.columns:
        df_plot["Status"] = df_plot["Labels"].map(label_map)
    else:
        df_plot["Status"] = "Unknown"
        
    for i, (p_col, f_col) in enumerate(pairs):
        sns.scatterplot(
            data=df_plot,
            x=p_col,
            y=f_col,
            hue="Status",
            palette={"Normal (0)": "#2b83ba", "Leak Event (1)": "#d7191c"},
            alpha=0.6,
            s=25,
            ax=axes[i]
        )
        axes[i].set_title(f"{p_col} vs. {f_col}", fontsize=12, fontweight="bold")
        axes[i].set_xlabel(p_col)
        axes[i].set_ylabel(f_col)
        
    plt.suptitle("Pressure vs. Water Flow Dynamics: Normal vs. Leakage Records", fontsize=15, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(output_dir, "eda_pressure_vs_flow.png")
    plt.savefig(path, dpi=300)
    plt.close()
    print(f"Saved: {path}")

def plot_correlation_heatmap(df: pd.DataFrame, output_dir: str = RESULTS_DIR):
    """Computes and visualizes Pearson correlation among hydraulic sensors."""
    features = [c for c in df.columns if "Pressure" in c or "Water Flow" in c]
    corr = df[features].corr()
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", cbar=True, square=True, linewidths=0.5)
    plt.title("Sensor Cross-Correlation Heatmap (Pressure & Flow)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(output_dir, "eda_correlation_heatmap.png")
    plt.savefig(path, dpi=300)
    plt.close()
    print(f"Saved: {path}")

def run_eda(df: pd.DataFrame, output_dir: str = RESULTS_DIR):
    """Executes all EDA routines."""
    print("=" * 60)
    print("MODULE 3: RUNNING EXPLORATORY DATA ANALYSIS")
    print("=" * 60)
    plot_distributions(df, output_dir)
    plot_pressure_vs_flow(df, output_dir)
    plot_correlation_heatmap(df, output_dir)
    print("EDA Visualizations saved successfully!")
    print("=" * 60)

if __name__ == "__main__":
    from data_loader import load_and_combine_data
    from preprocessing import preprocess_sensor_data
    
    raw = load_and_combine_data()
    _, _, clean_df, _ = preprocess_sensor_data(raw)
    run_eda(clean_df)
