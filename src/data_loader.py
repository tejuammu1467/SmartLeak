"""
Module 1: Data Collection & Loading
File: src/data_loader.py

Description:
------------
Loads the four real Excel datasets:
- CleanData.xlsx (or CleanData(1).xlsx)
- LeakEvent1.xlsx
- LeakEvent2.xlsx
- LeakEvent3.xlsx (or LeakEvent3(1).xlsx)

Attaches a 'Source' column to identify the event origin,
and combines them into a master pandas DataFrame.
"""

import os
import glob
import pandas as pd
from typing import Dict, Tuple

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

FILE_MAPPING = {
    "CleanData": ["CleanData.xlsx", "CleanData(1).xlsx"],
    "LeakEvent1": ["LeakEvent1.xlsx", "LeakEvent1(1).xlsx"],
    "LeakEvent2": ["LeakEvent2.xlsx", "LeakEvent2(1).xlsx"],
    "LeakEvent3": ["LeakEvent3.xlsx", "LeakEvent3(1).xlsx"]
}

def resolve_filepath(patterns, directory: str) -> str:
    """Finds an existing file from a list of possible filenames."""
    for pattern in patterns:
        path = os.path.join(directory, pattern)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"Could not find any of: {patterns} in {directory}")

def load_individual_datasets(dataset_dir: str = DATASET_DIR) -> Dict[str, pd.DataFrame]:
    """
    Loads all four individual Excel files into a dictionary of DataFrames.
    Adds a 'Source' column to each.
    """
    datasets = {}
    print("=" * 60)
    print("MODULE 1: LOADING REAL EXCEL DATASETS")
    print("=" * 60)
    
    for key, patterns in FILE_MAPPING.items():
        filepath = resolve_filepath(patterns, dataset_dir)
        print(f"Loading {key} from: {os.path.basename(filepath)} ...")
        df = pd.read_excel(filepath)
        df["Source"] = key
        datasets[key] = df
        print(f"  -> {key}: {df.shape[0]} rows, {df.shape[1]} columns")
        
    return datasets

def load_and_combine_data(dataset_dir: str = DATASET_DIR) -> pd.DataFrame:
    """
    Loads and concatenates the four datasets into a single DataFrame.
    Preserves all records and original column structure.
    """
    datasets = load_individual_datasets(dataset_dir)
    combined_df = pd.concat(list(datasets.values()), ignore_index=True)
    print("-" * 60)
    print(f"Total Combined Records: {combined_df.shape[0]} rows, {combined_df.shape[1]} columns")
    print(f"Sources distribution:\n{combined_df['Source'].value_counts().to_string()}")
    print("=" * 60)
    return combined_df

if __name__ == "__main__":
    combined_data = load_and_combine_data()
    print("Data loading completed successfully!")
