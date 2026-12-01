"""
Dataset Inspection Script
Author: Machine Learning Engineer & Python Developer
Project: Water Leakage Detection using DBSCAN

Purpose:
--------
This script checks and inspects the four real Excel datasets:
1. CleanData(1).xlsx  (Normal operation)
2. LeakEvent1.xlsx     (Leakage event 1)
3. LeakEvent2.xlsx     (Leakage event 2)
4. LeakEvent3(1).xlsx  (Leakage event 3)

It verifies that files exist, loads them, inspects column names, shapes,
data types, missing values, and checks the Labels column.
"""

import os
import glob
import pandas as pd

# Define the dataset directory path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

# Expected files (with possible variations like with/without (1))
EXPECTED_FILES = {
    "CleanData": ["CleanData(1).xlsx", "CleanData.xlsx"],
    "LeakEvent1": ["LeakEvent1.xlsx", "LeakEvent1(1).xlsx"],
    "LeakEvent2": ["LeakEvent2.xlsx", "LeakEvent2(1).xlsx"],
    "LeakEvent3": ["LeakEvent3(1).xlsx", "LeakEvent3.xlsx"]
}

def find_file(patterns, directory):
    """Finds an existing file matching one of the pattern filenames."""
    for pattern in patterns:
        path = os.path.join(directory, pattern)
        if os.path.exists(path):
            return path
    return None

def inspect_datasets():
    print("=" * 70)
    print("STEP 1: INSPECTION OF REAL WATER NETWORK SENSOR DATASETS")
    print("=" * 70)
    print(f"Checking dataset directory: {DATASET_DIR}\n")

    found_files = {}
    missing_files = []

    for key, patterns in EXPECTED_FILES.items():
        filepath = find_file(patterns, DATASET_DIR)
        if filepath:
            found_files[key] = filepath
            print(f"[FOUND] {key} -> {os.path.basename(filepath)}")
        else:
            missing_files.append(patterns[0])
            print(f"[MISSING] {key} -> Expected: {' or '.join(patterns)}")

    if missing_files:
        print("\n" + "!" * 70)
        print("ATTENTION REQUIRED:")
        print(f"Please copy the missing file(s) into the folder:")
        print(f"--> {DATASET_DIR}")
        print("Missing files:", missing_files)
        print("!" * 70)
        return False

    print("\nAll 4 datasets are detected! Inspecting each dataset in detail...\n")

    summary_records = []

    for name, filepath in found_files.items():
        print("-" * 70)
        print(f"Inspecting: {name} ({os.path.basename(filepath)})")
        print("-" * 70)

        # Read Excel file
        df = pd.read_excel(filepath)

        rows, cols = df.shape
        print(f"- Total Rows (Records): {rows}")
        print(f"- Total Columns (Features): {cols}")
        print(f"- Missing / Null Values: {df.isnull().sum().sum()}")
        print(f"- Duplicate Rows: {df.duplicated().sum()}")

        # Check Columns
        print("\n- Available Columns:")
        for col in df.columns:
            dtype = df[col].dtype
            null_count = df[col].isnull().sum()
            print(f"    * {col} (dtype: {dtype}, nulls: {null_count})")

        # Check Labels column if present
        label_cols = [c for c in df.columns if "label" in c.lower()]
        if label_cols:
            for lcol in label_cols:
                print(f"\n- Label Distribution for '{lcol}':")
                print(df[lcol].value_counts(dropna=False).to_string())
        else:
            print("\n- No column named 'Labels' found directly.")

        # Display preview of first 3 rows
        print("\n- First 3 rows preview:")
        print(df.head(3).to_string())
        print("\n")

        summary_records.append({
            "Dataset": name,
            "Filename": os.path.basename(filepath),
            "Rows": rows,
            "Columns": cols,
            "Missing Values": df.isnull().sum().sum(),
            "Duplicates": df.duplicated().sum()
        })

    summary_df = pd.DataFrame(summary_records)
    print("=" * 70)
    print("DATASET INSPECTION SUMMARY TABLE:")
    print("=" * 70)
    print(summary_df.to_string(index=False))
    print("=" * 70)
    print("Inspection complete! All files verified successfully.")
    return True

if __name__ == "__main__":
    inspect_datasets()
