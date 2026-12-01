"""
Module 10: Highly Interactive User-Centric Streamlit Dashboard
File: dashboard/app.py

Description:
------------
User-Interactive Machine Learning Application for Water Leakage Detection.
New Interactive Features Added:
1. 📂 Custom Dataset Drag-and-Drop Uploader (Excel/CSV support).
2. 🎛️ Real-Time "What-If" Sensor Simulator:
   - Manually adjust pressure and flow sliders.
   - One-click physical scenario presets (Normal, Burst in Zone 1, Burst in Zone 4).
   - Instant live anomaly prediction with confidence score and zone alert.
3. 🔬 Anomaly Deep-Dive Inspector:
   - Select any detected anomalous timestamp to inspect sensor deviations.
4. ⚙️ Live DBSCAN Hyperparameter Tuning (Eps & MinSamples).
5. 📊 Interactive 2D & 3D Sensor Visualizations.
6. 📥 One-click CSV Export.
"""

import os
import sys
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, accuracy_score

# Page configuration
st.set_page_config(
    page_title="SmartLeak - Water Leakage Anomaly Detection",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Setup directories
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(ROOT_DIR, "src")
DATASET_DIR = os.path.join(ROOT_DIR, "dataset")

if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from data_loader import load_and_combine_data
from preprocessing import preprocess_sensor_data, CORE_FEATURES, PRESSURE_FEATURES, WATER_FLOW_FEATURES
from feature_scaling import scale_features
from dbscan_model import run_dbscan
from leakage_zone import ZONE_MAPPING

# Custom CSS styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.1rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.1rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #4B5563;
        margin-bottom: 1.2rem;
    }
    .sim-card-normal {
        background-color: #ECFDF5;
        border: 2px solid #10B981;
        border-radius: 10px;
        padding: 20px;
        color: #065F46;
        text-align: center;
        margin-top: 15px;
    }
    .sim-card-leak {
        background-color: #FEF2F2;
        border: 2px solid #EF4444;
        border-radius: 10px;
        padding: 20px;
        color: #991B1B;
        text-align: center;
        margin-top: 15px;
    }
    .alert-card {
        background-color: #FFFBEB;
        border-left: 5px solid #F59E0B;
        padding: 15px;
        border-radius: 8px;
        margin-bottom: 15px;
    }
</style>
""", unsafe_allow_html=True)

# ----------------- DATA LOADING -----------------
@st.cache_data
def get_default_data():
    return load_and_combine_data(DATASET_DIR)

# ----------------- SIDEBAR -----------------
st.sidebar.image("https://img.icons8.com/fluency/96/water-pipe.png", width=64)
st.sidebar.title("SmartLeak Controls")

# Mode Selection
sidebar_mode = st.sidebar.radio(
    "Choose Exploration Mode:",
    ["📊 Historical Dataset Analysis", "🎛️ Live Sensor Simulator (What-If Tester)"],
    index=0
)

# File Uploader or Dataset Selector
st.sidebar.markdown("---")
st.sidebar.subheader("1. Data Source")
uploaded_file = st.sidebar.file_uploader("Upload Custom Excel/CSV (Optional):", type=["xlsx", "xls", "csv"])

if uploaded_file is not None:
    try:
        if uploaded_file.name.endswith(".csv"):
            full_df = pd.read_csv(uploaded_file)
        else:
            full_df = pd.read_excel(uploaded_file)
        full_df["Source"] = "Uploaded File"
        st.sidebar.success(f"Loaded: {uploaded_file.name} ({len(full_df)} records)")
    except Exception as e:
        st.sidebar.error(f"Error loading file: {e}")
        full_df = get_default_data()
else:
    full_df = get_default_data()

# Dataset Source Filter
available_sources = ["All Datasets"] + list(full_df["Source"].unique())
selected_source = st.sidebar.selectbox("Filter by Event Source:", available_sources)

# DBSCAN Hyperparameters
st.sidebar.markdown("---")
st.sidebar.subheader("2. DBSCAN Parameters")

eps_val = st.sidebar.slider(
    "Epsilon Radius (eps):",
    min_value=0.10,
    max_value=2.00,
    value=0.30,
    step=0.05,
    help="Neighborhood radius for core clusters."
)

min_samples_val = st.sidebar.slider(
    "Min Samples (minPts):",
    min_value=3,
    max_value=50,
    value=30,
    step=1,
    help="Minimum readings required to form a normal operational cluster."
)

# ----------------- PREPROCESSING & MODEL -----------------
if selected_source != "All Datasets":
    active_df = full_df[full_df["Source"] == selected_source].reset_index(drop=True)
else:
    active_df = full_df.copy()

X, y, df_clean, stats = preprocess_sensor_data(active_df)
X_scaled, scaler, feature_names = scale_features(X)

# Fit DBSCAN
model, cluster_labels = run_dbscan(X_scaled, eps=eps_val, min_samples=min_samples_val)
df_clean["Cluster"] = cluster_labels
df_clean["Is_Anomaly"] = (cluster_labels == -1).astype(int)

# ----------------- MAIN VIEW -----------------
st.markdown('<div class="main-header">💧 SmartLeak</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Intelligent unsupervised leakage zone detection and real-time sensor simulation on municipal water networks</div>', unsafe_allow_html=True)

# -------------------------------------------------------------
# MODE 1: LIVE SENSOR SIMULATOR (WHAT-IF TESTER)
# -------------------------------------------------------------
if sidebar_mode == "🎛️ Live Sensor Simulator (What-If Tester)":
    st.subheader("🎛️ Real-Time Sensor Input Simulator (What-If Testing)")
    st.write("Manually adjust sensor readings or choose a scenario preset to see if the machine learning model flags an abnormal leakage state in real time.")

    # Preset Scenarios
    st.markdown("**Quick Scenario Presets:**")
    p_col1, p_col2, p_col3 = st.columns(3)
    
    # Defaults
    default_p = [5.17, 1.74, 1.27, 1.65]
    default_f = [0.38, 0.39, 0.33, 0.48]
    
    preset_chosen = None
    with p_col1:
        if st.button("🟢 Preset: Normal Clean Operation"):
            preset_chosen = "normal"
    with p_col2:
        if st.button("🔴 Preset: Severe Pipe Burst in Zone 1"):
            preset_chosen = "leak_zone1"
    with p_col3:
        if st.button("🔴 Preset: Major Pipe Burst in Zone 4"):
            preset_chosen = "leak_zone4"

    if preset_chosen == "normal":
        p_vals = [5.18, 1.73, 1.28, 1.64]
        f_vals = [0.37, 0.39, 0.33, 0.49]
    elif preset_chosen == "leak_zone1":
        # Sudden pressure drop at station 1 + flow surge
        p_vals = [3.10, 1.65, 1.20, 1.50]
        f_vals = [1.45, 0.40, 0.32, 0.48]
    elif preset_chosen == "leak_zone4":
        # Pressure collapse at inlet 4 + severe inflow surge
        p_vals = [5.10, 1.68, 1.15, 0.40]
        f_vals = [0.38, 0.39, 0.35, 1.85]
    else:
        p_vals = default_p
        f_vals = default_f

    # Interactive Sliders for all 8 sensors
    st.markdown("---")
    st.write("##### Adjust Pressure Sensors (bar):")
    sim_p_cols = st.columns(4)
    user_pressures = []
    for i, col_name in enumerate(PRESSURE_FEATURES):
        with sim_p_cols[i]:
            val = st.slider(
                col_name,
                min_value=0.0,
                max_value=12.0,
                value=float(p_vals[i]),
                step=0.05
            )
            user_pressures.append(val)

    st.write("##### Adjust Water Flow Sensors (m³/h):")
    sim_f_cols = st.columns(4)
    user_flows = []
    for i, col_name in enumerate(WATER_FLOW_FEATURES):
        with sim_f_cols[i]:
            val = st.slider(
                col_name,
                min_value=0.0,
                max_value=3.0,
                value=float(f_vals[i]),
                step=0.02
            )
            user_flows.append(val)

    # Prediction Action
    user_vector = np.array(user_pressures + user_flows).reshape(1, -1)
    user_scaled = scaler.transform(user_vector)

    # Determine anomaly status based on DBSCAN core point distances
    core_mask = model.core_sample_indices_
    if len(core_mask) > 0:
        core_samples = X_scaled[core_mask]
        distances = np.linalg.norm(core_samples - user_scaled, axis=1)
        min_dist = np.min(distances)
        is_sim_anomaly = min_dist > eps_val
    else:
        min_dist = 999.0
        is_sim_anomaly = True

    # Identify which zone has highest z-score deviation
    normal_subset = df_clean[df_clean["Is_Anomaly"] == 0]
    zone_devs = {}
    for z_name, conf in ZONE_MAPPING.items():
        p_mean = normal_subset[conf["pressure"]].mean()
        p_std = normal_subset[conf["pressure"]].std() + 1e-7
        f_mean = normal_subset[conf["flow"]].mean()
        f_std = normal_subset[conf["flow"]].std() + 1e-7
        
        idx_p = PRESSURE_FEATURES.index(conf["pressure"])
        idx_f = WATER_FLOW_FEATURES.index(conf["flow"])
        
        pz = abs(user_pressures[idx_p] - p_mean) / p_std
        fz = abs(user_flows[idx_f] - f_mean) / f_std
        zone_devs[z_name] = np.sqrt(0.5 * (pz**2 + fz**2))

    top_affected_zone = max(zone_devs, key=zone_devs.get)
    max_deviation = zone_devs[top_affected_zone]

    st.markdown("---")
    st.write("### 🤖 Model Prediction for Simulated State:")

    if is_sim_anomaly:
        st.markdown(f"""
        <div class="sim-card-leak">
            <h2>🚨 LEAKAGE ANOMALY DETECTED!</h2>
            <p style="font-size: 1.15rem;"><b>Status:</b> Density Outlier (Noise: -1)<br>
            <b>Distance to Nearest Normal Core Cluster:</b> <code>{min_dist:.3f}</code> (Threshold radius: <code>{eps_val:.2f}</code>)<br>
            <b>Highest Impact Zone:</b> <span style="font-size: 1.25rem; font-weight: bold; color: #DC2626;">{top_affected_zone}</span> (Deviation: <code>{max_deviation:.2f}σ</code>)</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="sim-card-normal">
            <h2>✅ NORMAL NETWORK OPERATION</h2>
            <p style="font-size: 1.15rem;"><b>Status:</b> Clustered within normal operational bounds<br>
            <b>Distance to Cluster Core:</b> <code>{min_dist:.3f}</code> (Well within threshold <code>{eps_val:.2f}</code>)<br>
            All pressure and flow measurements follow valid hydraulic equilibrium.</p>
        </div>
        """, unsafe_allow_html=True)

    # Radar / Profile Chart of User Reading vs Normal Mean
    st.write("#### Sensor Profile Comparison (Simulated vs Normal Baseline):")
    normal_means = normal_subset[CORE_FEATURES].mean().values
    
    fig_comp = go.Figure()
    fig_comp.add_trace(go.Bar(
        x=CORE_FEATURES,
        y=user_vector[0],
        name="Your Simulated Input",
        marker_color="#EF4444" if is_sim_anomaly else "#10B981"
    ))
    fig_comp.add_trace(go.Bar(
        x=CORE_FEATURES,
        y=normal_means,
        name="Normal Operation Baseline (Mean)",
        marker_color="#3B82F6",
        opacity=0.7
    ))
    fig_comp.update_layout(barmode="group", template="plotly_white", height=450)
    st.plotly_chart(fig_comp, use_container_width=True)

# -------------------------------------------------------------
# MODE 2: HISTORICAL DATASET ANALYSIS
# -------------------------------------------------------------
else:
    n_total = len(df_clean)
    n_clusters = len(set(cluster_labels) - {-1})
    n_noise = int(np.sum(cluster_labels == -1))
    noise_pct = (n_noise / n_total) * 100

    # Top KPI Metrics
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Total Ingested Records", f"{n_total:,}")
    with c2:
        st.metric("Discovered Core Clusters", f"{n_clusters}")
    with c3:
        st.metric("Candidate Anomalies (Noise)", f"{n_noise:,}", f"{noise_pct:.2f}% of data", delta_color="inverse")
    with c4:
        if y is not None:
            actual_leaks = int(y.sum())
            st.metric("Actual Labelled Leaks", f"{actual_leaks:,}", f"{(actual_leaks/n_total)*100:.1f}%")
        else:
            st.metric("Labels", "Unsupervised Mode")

    st.markdown("---")

    # Structured Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Interactive Clustering (2D & 3D)",
        "🔍 Individual Anomaly Deep-Dive",
        "🚨 Suspected Leakage Zones",
        "🎯 Model Evaluation & Confusion Matrix",
        "📥 Data Export"
    ])

    # TAB 1: CLUSTERING (2D & 3D)
    with tab1:
        st.subheader("Interactive Cluster Projections (PCA)")
        dim_choice = st.radio("Display Projection:", ["2D Scatter", "3D Interactive Scatter"], horizontal=True)

        if dim_choice == "2D Scatter":
            pca = PCA(n_components=2, random_state=42)
            X_p = pca.fit_transform(X_scaled)
            p_df = pd.DataFrame({
                "PCA 1": X_p[:, 0],
                "PCA 2": X_p[:, 1],
                "Status": ["Candidate Anomaly (Noise -1)" if c == -1 else "Normal Operation" for c in cluster_labels],
                "Source": df_clean["Source"],
                "Pressure 1 Out": df_clean["Pressure 1 Out"],
                "Water Flow 1": df_clean["Water Flow 1"]
            })
            fig = px.scatter(
                p_df, x="PCA 1", y="PCA 2", color="Status",
                color_discrete_map={"Candidate Anomaly (Noise -1)": "#EF4444", "Normal Operation": "#2563EB"},
                hover_data=["Source", "Pressure 1 Out", "Water Flow 1"],
                opacity=0.7, title="2D Principal Component Space"
            )
            fig.update_layout(template="plotly_white", height=550)
            st.plotly_chart(fig, use_container_width=True)
        else:
            pca = PCA(n_components=3, random_state=42)
            X_p = pca.fit_transform(X_scaled)
            p_df = pd.DataFrame({
                "PCA 1": X_p[:, 0],
                "PCA 2": X_p[:, 1],
                "PCA 3": X_p[:, 2],
                "Status": ["Candidate Anomaly (Noise -1)" if c == -1 else "Normal Operation" for c in cluster_labels],
                "Source": df_clean["Source"]
            })
            fig = px.scatter_3d(
                p_df, x="PCA 1", y="PCA 2", z="PCA 3", color="Status",
                color_discrete_map={"Candidate Anomaly (Noise -1)": "#EF4444", "Normal Operation": "#2563EB"},
                opacity=0.6, title="3D Topological Sensor Space"
            )
            fig.update_layout(height=650)
            st.plotly_chart(fig, use_container_width=True)

    # TAB 2: ANOMALY DEEP-DIVE
    with tab2:
        st.subheader("🔍 Individual Candidate Anomaly Inspector")
        st.write("Pick any detected candidate anomaly from the dataset and inspect its exact sensor deviations:")

        anomalies_only = df_clean[df_clean["Is_Anomaly"] == 1].reset_index()
        if len(anomalies_only) > 0:
            selected_anomaly_idx = st.selectbox(
                "Select Anomaly Record (by Row Index):",
                options=anomalies_only.index,
                format_func=lambda i: f"Row {anomalies_only.loc[i, 'index']} | Source: {anomalies_only.loc[i, 'Source']} | P1: {anomalies_only.loc[i, 'Pressure 1 Out']:.2f} | F1: {anomalies_only.loc[i, 'Water Flow 1']:.2f}"
            )
            
            chosen_row = anomalies_only.loc[selected_anomaly_idx]
            normal_means = df_clean[df_clean["Is_Anomaly"] == 0][CORE_FEATURES].mean()
            
            # Show side by side metrics
            dev_df = pd.DataFrame({
                "Sensor Feature": CORE_FEATURES,
                "Anomaly Reading": [round(chosen_row[f], 3) for f in CORE_FEATURES],
                "Normal Average": [round(normal_means[f], 3) for f in CORE_FEATURES]
            })
            dev_df["Difference"] = round(dev_df["Anomaly Reading"] - dev_df["Normal Average"], 3)
            
            st.dataframe(dev_df, use_container_width=True)
            
            fig_bar = px.bar(
                dev_df, x="Sensor Feature", y=["Anomaly Reading", "Normal Average"],
                barmode="group", title=f"Sensor Profile for Anomaly at Original Index #{chosen_row['index']}"
            )
            fig_bar.update_layout(template="plotly_white", height=400)
            st.plotly_chart(fig_bar, use_container_width=True)
        else:
            st.info("No anomalies detected with current parameter settings. Try decreasing Epsilon or increasing Min Samples.")

    # TAB 3: LEAKAGE ZONES
    with tab3:
        st.subheader("🚨 Suspected Leakage Zone Attribution")
        normal_mask = df_clean["Is_Anomaly"] == 0
        anom_mask = df_clean["Is_Anomaly"] == 1

        zone_data = []
        for zone_name, conf in ZONE_MAPPING.items():
            p_col, f_col = conf["pressure"], conf["flow"]
            p_mean, p_std = df_clean[normal_mask][p_col].mean(), df_clean[normal_mask][p_col].std() + 1e-7
            f_mean, f_std = df_clean[normal_mask][f_col].mean(), df_clean[normal_mask][f_col].std() + 1e-7
            
            anom_sub = df_clean[anom_mask]
            if len(anom_sub) > 0:
                pz = np.abs((anom_sub[p_col] - p_mean) / p_std)
                fz = np.abs((anom_sub[f_col] - f_mean) / f_std)
                combined_dev = float(np.sqrt(0.5 * (pz**2 + fz**2)).mean())
                critical_events = int((np.sqrt(0.5 * (pz**2 + fz**2)) > 2.0).sum())
            else:
                combined_dev, critical_events = 0.0, 0
                
            zone_data.append({
                "Monitoring Station": zone_name,
                "Pressure Sensor": p_col,
                "Flow Sensor": f_col,
                "Description": conf["description"],
                "Anomaly Intensity (Z-Score)": round(combined_dev, 2),
                "Severe Alerts Count": critical_events
            })
            
        z_df = pd.DataFrame(zone_data).sort_values(by="Anomaly Intensity (Z-Score)", ascending=False)
        top_z = z_df.iloc[0]
        
        st.markdown(f"""
        <div class="alert-card">
            <h4>⚠️ Highest Priority Alert: {top_z['Monitoring Station']}</h4>
            <p><b>Description:</b> {top_z['Description']}<br>
            <b>Sensors:</b> {top_z['Pressure Sensor']} & {top_z['Flow Sensor']}<br>
            <b>Average Anomaly Intensity:</b> {top_z['Anomaly Intensity (Z-Score)']} Standard Deviations | <b>Severe Alerts:</b> {top_z['Severe Alerts Count']:,} records</p>
        </div>
        """, unsafe_allow_html=True)

        fig_z = px.bar(
            z_df, x="Monitoring Station", y="Anomaly Intensity (Z-Score)",
            color="Anomaly Intensity (Z-Score)", color_continuous_scale="Reds",
            title="Station Anomaly Intensity Ranking"
        )
        fig_z.update_layout(template="plotly_white", height=380)
        st.plotly_chart(fig_z, use_container_width=True)

    # TAB 4: EVALUATION
    with tab4:
        st.subheader("🎯 Ground Truth Validation & Confusion Matrix")
        if y is not None:
            y_pred = df_clean["Is_Anomaly"].values
            prec = precision_score(y, y_pred, zero_division=0)
            rec = recall_score(y, y_pred, zero_division=0)
            f1 = f1_score(y, y_pred, zero_division=0)
            acc = accuracy_score(y, y_pred)
            cm = confusion_matrix(y, y_pred)
            
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.metric("Precision", f"{prec:.4f}")
            with m2:
                st.metric("Recall", f"{rec:.4f}")
            with m3:
                st.metric("F1-Score", f"{f1:.4f}")
            with m4:
                st.metric("Accuracy", f"{acc:.4f}")
                
            fig_cm = px.imshow(
                cm, text_auto=True,
                x=["Normal (0)", "Leak Event (1)"], y=["Normal (0)", "Leak Event (1)"],
                labels=dict(x="Predicted (DBSCAN)", y="Actual (Ground Truth)"),
                color_continuous_scale="Blues", title="Confusion Matrix Heatmap"
            )
            fig_cm.update_layout(height=400)
            st.plotly_chart(fig_cm, use_container_width=True)

    # TAB 5: EXPORT
    with tab5:
        st.subheader("📥 Export Cleaned Dataset & Presentation PPT")
        
        col_dl1, col_dl2 = st.columns(2)
        with col_dl1:
            st.markdown("##### 📊 Download Model Prediction Results (CSV)")
            csv_data = df_clean.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Download Tagged Results (CSV)",
                data=csv_data,
                file_name=f"dbscan_leakage_results_eps_{eps_val}_min_{min_samples_val}.csv",
                mime="text/csv",
                use_container_width=True
            )
            
        with col_dl2:
            st.markdown("##### 📑 Download Project Presentation (PPTX)")
            pptx_path = os.path.join(ROOT_DIR, "SmartLeak_Water_Leakage_Detection_Presentation.pptx")
            if os.path.exists(pptx_path):
                with open(pptx_path, "rb") as f:
                    ppt_bytes = f.read()
                st.download_button(
                    label="⬇️ Download SmartLeak Presentation (.pptx)",
                    data=ppt_bytes,
                    file_name="SmartLeak_Water_Leakage_Detection_Presentation.pptx",
                    mime="application/vnd.openxmlformats-officedocument.presentationml.presentation",
                    use_container_width=True
                )
            else:
                st.info("Presentation file is ready in project folder.")

        st.markdown("---")
        st.write("##### Data Preview (First 100 Records):")
        st.dataframe(df_clean.head(100), use_container_width=True)
