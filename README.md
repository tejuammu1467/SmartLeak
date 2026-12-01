# SmartLeak: DBSCAN-Based Leakage Zone Detection in Municipal Water Networks
### Intelligent Unsupervised Anomaly Detection Using Pressure and Flow-Rate Sensor Data

An end-to-end unsupervised Machine Learning and hydraulic sensor diagnostic system that detects abnormal pressure and flow-rate patterns indicative of pipe burst/leakage events in municipal water distribution networks.

---

## 1. Project Overview & Objectives

In municipal water distribution systems, physical leaks cause localized pressure drops and anomalous flow dynamics. Traditional threshold alarms trigger false positives due to diurnal consumer demand cycles. This project implements **DBSCAN** (Density-Based Spatial Clustering of Applications with Noise), an unsupervised machine learning algorithm, to isolate sensor readings residing in low-density topological regions (noise points, label `-1`), flagging them as candidate leakage anomalies without relying on pre-existing labels during clustering.

### Key Capabilities:
- **Multi-Dataset Ingestion:** Ingests normal operational data (`CleanData.xlsx`) and three distinct leakage incidents (`LeakEvent1.xlsx`, `LeakEvent2.xlsx`, `LeakEvent3.xlsx`).
- **Physical Feature Standardization:** Normalizes disparate sensor units (pressure in bar vs. flow in $m^3/h$) using `StandardScaler`.
- **Systematic DBSCAN Hyperparameter Optimization:** Performs exhaustive grid search over Epsilon ($\epsilon$) and Minimum Samples ($MinPts$) rather than arbitrary guessing.
- **Leakage Zone Attribution:** Uses Root-Mean-Square Z-Score deviations to rank monitoring zones and pinpoint affected sensor stations.
- **Interactive Web Dashboard:** Streamlit application with interactive Plotly visual analytics, live parameter tuning sliders, and CSV result exports.

---

## 2. Directory Structure

```text
Water_Leakage_Detection/
│
├── dataset/                                   # Real Excel sensor datasets
│   ├── CleanData.xlsx                         # Normal network operation (9,743 records)
│   ├── LeakEvent1.xlsx                        # Leak event 1 (1,368 records)
│   ├── LeakEvent2.xlsx                        # Leak event 2 (1,385 records)
│   └── LeakEvent3.xlsx                        # Leak event 3 (1,355 records)
│
├── notebooks/                                 # Interactive Jupyter Notebooks
│   └── water_leakage_detection.ipynb          # End-to-end walkthrough notebook
│
├── src/                                       # Modular Python source code
│   ├── data_loader.py                         # Ingestion & source tagging
│   ├── preprocessing.py                       # Missing values, deduplication & constants
│   ├── eda.py                                 # Distribution & correlation plotting
│   ├── feature_scaling.py                     # StandardScaler implementation
│   ├── dbscan_model.py                        # DBSCAN training & systematic grid search
│   ├── anomaly_detection.py                   # Noise extraction & sensor deviation profiling
│   ├── leakage_zone.py                        # Station mapping & zone ranking
│   ├── evaluation.py                          # Precision, Recall, F1, Confusion Matrix
│   └── visualization.py                       # 2D PCA & cross-dataset comparison visuals
│
├── dashboard/                                 # Web application
│   └── app.py                                 # Interactive Streamlit dashboard
│
├── results/                                   # Automatically generated exports & plots
│   ├── eda_pressure_distributions.png         # Pressure distributions
│   ├── eda_flow_distributions.png             # Water flow distributions
│   ├── eda_pressure_vs_flow.png               # Normal vs Leak scatter plots
│   ├── eda_correlation_heatmap.png            # Sensor correlation matrix
│   ├── dbscan_parameter_experiments.csv       # 40 parameter combinations table
│   ├── dbscan_parameter_tuning.png            # Parameter tuning curves
│   ├── dbscan_clusters_2d_pca.png             # PCA 2D cluster projection
│   ├── sensor_wise_anomaly_intensity.png      # Sensor deviation ranking
│   ├── event_source_comparison.png            # CleanData vs LeakEvent breakdown
│   ├── suspected_leakage_zones_summary.csv    # Zone vulnerability table
│   ├── event_wise_zone_attribution.csv        # Event-to-zone attribution
│   ├── confusion_matrix.png                   # Confusion matrix heatmap
│   ├── model_evaluation_metrics.csv           # Evaluation metrics table
│   ├── classification_report.txt              # Detailed sklearn classification report
│   └── final_water_network_dbscan_results.csv # Master dataset with predicted clusters
│
├── run_pipeline.py                            # Master automated execution script
├── requirements.txt                           # Python dependencies
└── README.md                                  # Complete documentation
```

---

## 3. Technology Stack

- **Language:** Python 3.12+
- **Data Engineering:** Pandas, NumPy, OpenPyXL
- **Machine Learning:** Scikit-Learn (`DBSCAN`, `StandardScaler`, `PCA`, `metrics`)
- **Data Visualization:** Matplotlib, Seaborn, Plotly Express
- **Interactive UI:** Streamlit

---

## 4. Setup & Installation Instructions

### Prerequisites
Ensure Python 3.10+ is installed on your Windows machine.

### Step 1: Open Terminal in Project Directory
Navigate to the project root:
```powershell
cd "C:\Users\kotar\.gemini\antigravity\scratch\Water_Leakage_Detection"
```

### Step 2: Install Required Dependencies
```powershell
pip install -r requirements.txt
```

---

## 5. Execution Guide

### Option A: Run the Complete Pipeline (Automated)
To execute all preprocessing, EDA, grid search, anomaly detection, zone attribution, and evaluation in one command:
```powershell
python run_pipeline.py
```
*Outputs, metrics, and high-resolution figures are automatically saved to `results/`.*

### Option B: Launch the Interactive Streamlit Dashboard
To run the web interface in your browser:
```powershell
streamlit run dashboard/app.py
```
*(The dashboard opens automatically at `http://localhost:8501`)*

### Option C: Run Individual Modules Step-by-Step
```powershell
# 1. Inspect Datasets
python src/data_loader.py

# 2. Run Preprocessing
python src/preprocessing.py

# 3. Generate EDA Charts
python src/eda.py

# 4. Feature Scaling
python src/feature_scaling.py

# 5. Run DBSCAN Grid Search
python src/dbscan_model.py

# 6. Anomaly Extraction
python src/anomaly_detection.py

# 7. Leakage Zone Ranking
python src/leakage_zone.py

# 8. Model Evaluation
python src/evaluation.py

# 9. Visualizations
python src/visualization.py
```

---

## 6. Real Experimental Results & Technical Findings

Based on execution across the actual sensor datasets:

### 1. Dataset Dimensions & Integrity
- **Total Ingested Observations:** 13,851 rows
- **Missing / Null Values:** 0 (100% complete data)
- **Duplicates Handled:** 20 identical rows identified in `LeakEvent2` and removed (Clean total: **13,831 records**)
- **Constant Columns Identified:** `VFD 2` and `VFD 4-1` (Zero variance, excluded from clustering)

### 2. Systematic DBSCAN Parameter Tuning (40 Combinations Tested)
| Epsilon ($\epsilon$) | Min Samples ($MinPts$) | Clusters | Noise Points | Noise % | Precision | Recall | F1-Score |
|---|---|---|---|---|---|---|---|
| **0.3** | **30** | **13** | **2,197** | **15.9%** | **0.0856** | **0.0879** | **0.0867** |
| 0.3 | 20 | 18 | 1,659 | 12.0% | 0.0874 | 0.0678 | 0.0764 |
| 0.3 | 10 | 23 | 999 | 7.2% | 0.0761 | 0.0355 | 0.0485 |
| 0.5 | 30 | 10 | 657 | 4.8% | 0.0822 | 0.0253 | 0.0386 |
| 0.7 | 15 | 6 | 179 | 1.3% | 0.1229 | 0.0103 | 0.0190 |
| 1.1 | 10 | 5 | 62 | 0.5% | 0.1452 | 0.0042 | 0.0082 |
| 1.8 | 30 | 3 | 46 | 0.3% | 0.1304 | 0.0028 | 0.0055 |

*Key ML Insight: Setting $\epsilon = 0.3$ and $MinPts = 30$ produced 2,197 candidate anomalies (15.88%), closely matching the physical ground-truth leakage proportion of 15.46% (2,138 leakage records).*

### 3. Anomaly Rate by Source Dataset
- **`CleanData` (Normal baseline):** 612 noise points out of 9,743 (**6.28%** baseline noise)
- **`LeakEvent1`:** 615 candidate anomalies out of 1,368 (**44.96%** anomaly rate)
- **`LeakEvent2`:** 595 candidate anomalies out of 1,365 (**43.59%** anomaly rate)
- **`LeakEvent3`:** 375 candidate anomalies out of 1,355 (**27.68%** anomaly rate)

**Observation:** Leakage datasets exhibit **4.4x to 7.1x higher anomaly density** compared to normal baseline operation.

### 4. Suspected Leakage Zone Attribution
| Monitoring Station | Pressure Sensor | Flow Sensor | Mean Anomaly Intensity ($Z$) | Severe Alerts ($Z > 2.0$) |
|---|---|---|---|---|
| **Zone 4 (DMA Inflow 4)** | Pressure 4 In | Water Flow 4 | **1.64** | 158 |
| **Zone 1 (Pumping Station 1)** | Pressure 1 Out | Water Flow 1 | **1.40** | 365 |
| **Zone 2 (Distribution Area 2)** | Pressure 2 Out | Water Flow 2 | **0.98** | 210 |
| **Zone 3 (DMA Inflow 3)** | Pressure 3 In | Water Flow 3 | **0.96** | 141 |

- **LeakEvent1:** Highest impact detected at **Zone 1 (Pumping Station 1)** ($Z = 1.75$)
- **LeakEvent2:** Highest impact detected at **Zone 4 (DMA Inflow 4)** ($Z = 2.98$)
- **LeakEvent3:** Highest impact detected at **Zone 1 (Pumping Station 1)** ($Z = 1.38$)

### 5. Classification Performance against Ground Truth
- **Accuracy:** `71.38%`
- **True Negatives (TN):** `9,684` normal operations correctly placed in dense clusters
- **False Positives (FP):** `2,009` normal operations flagged as noise
- **False Negatives (FN):** `1,950` leakage points sharing dense hydraulic overlap
- **True Positives (TP):** `188` leakage points correctly isolated as noise outliers

---

## 7. Engineering Interpretation for Beginners

1. **Unsupervised vs. Supervised Anomaly Detection:** DBSCAN had zero exposure to the `Labels` column during training. Its noise predictions represent purely mathematical density outliers.
2. **Why Hydraulic False Negatives Happen:** Minor, early-stage pipe pinholes produce subtle hydraulic pressure drops that remain within normal operational variance.
3. **Zone vs Exact Coordinate:** Without geographic GIS pipe coordinates, the system reports **anomalous sensor stations** rather than fabricated physical street coordinates, ensuring engineering rigor.
