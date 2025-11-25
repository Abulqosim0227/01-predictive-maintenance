"""
Data Loader for NASA C-MAPSS Dataset

This module downloads and loads the NASA Turbofan Engine Degradation dataset.
"""

import os
import zipfile
import requests
import pandas as pd
import numpy as np
from pathlib import Path


# Dataset URLs
DATASET_URL = "https://ti.arc.nasa.gov/c/6/"
DATASET_FILE = "CMAPSSData.zip"

# Column names for the dataset
INDEX_NAMES = ['unit_number', 'time_cycles']
SETTING_NAMES = ['setting_1', 'setting_2', 'setting_3']
SENSOR_NAMES = [f'sensor_{i}' for i in range(1, 22)]
COLUMN_NAMES = INDEX_NAMES + SETTING_NAMES + SENSOR_NAMES


def download_dataset(data_dir='../data/raw'):
    """
    Download NASA C-MAPSS dataset

    Args:
        data_dir: Directory to save the dataset
    """
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)

    zip_path = data_path / DATASET_FILE

    if zip_path.exists():
        print(f"Dataset already exists at {zip_path}")
        return str(zip_path)

    print(f"Downloading dataset from {DATASET_URL}...")

    try:
        response = requests.get(DATASET_URL, stream=True)
        response.raise_for_status()

        with open(zip_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)

        print(f"Download complete: {zip_path}")
        return str(zip_path)

    except Exception as e:
        print(f"Error downloading dataset: {e}")
        print("\nManual download instructions:")
        print("1. Visit: https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/")
        print("2. Download 'Turbofan Engine Degradation Simulation Data Set'")
        print(f"3. Save as: {zip_path}")
        return None


def extract_dataset(zip_path, extract_dir='../data/raw'):
    """
    Extract downloaded dataset

    Args:
        zip_path: Path to zip file
        extract_dir: Directory to extract to
    """
    extract_path = Path(extract_dir)
    extract_path.mkdir(parents=True, exist_ok=True)

    print(f"Extracting dataset to {extract_path}...")

    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_path)
        print("Extraction complete!")
        return str(extract_path)

    except Exception as e:
        print(f"Error extracting dataset: {e}")
        return None


def load_data(dataset_name='FD001', data_dir='../data/raw'):
    """
    Load specific dataset from NASA C-MAPSS

    Args:
        dataset_name: One of ['FD001', 'FD002', 'FD003', 'FD004']
        data_dir: Directory containing the data files

    Returns:
        train_df: Training data
        test_df: Test data
        rul_df: Remaining Useful Life for test data
    """
    data_path = Path(data_dir)

    # File paths
    train_file = data_path / f'train_{dataset_name}.txt'
    test_file = data_path / f'test_{dataset_name}.txt'
    rul_file = data_path / f'RUL_{dataset_name}.txt'

    # Load training data
    print(f"Loading {dataset_name} training data...")
    train_df = pd.read_csv(train_file, sep='\s+', header=None, names=COLUMN_NAMES)

    # Load test data
    print(f"Loading {dataset_name} test data...")
    test_df = pd.read_csv(test_file, sep='\s+', header=None, names=COLUMN_NAMES)

    # Load RUL (Remaining Useful Life) for test data
    print(f"Loading {dataset_name} RUL data...")
    rul_df = pd.read_csv(rul_file, sep='\s+', header=None, names=['RUL'])

    print(f"\nDataset loaded successfully!")
    print(f"Training samples: {len(train_df)}")
    print(f"Test samples: {len(test_df)}")
    print(f"Unique engines in training: {train_df['unit_number'].nunique()}")
    print(f"Unique engines in test: {test_df['unit_number'].nunique()}")

    return train_df, test_df, rul_df


def add_rul_column(df):
    """
    Calculate and add Remaining Useful Life (RUL) column to training data

    For each engine:
    - Find the maximum cycle (failure point)
    - RUL = max_cycle - current_cycle

    Args:
        df: DataFrame with 'unit_number' and 'time_cycles' columns

    Returns:
        DataFrame with added 'RUL' column
    """
    # Get maximum cycle for each engine
    max_cycles = df.groupby('unit_number')['time_cycles'].max().reset_index()
    max_cycles.columns = ['unit_number', 'max_cycle']

    # Merge with original data
    df = df.merge(max_cycles, on='unit_number', how='left')

    # Calculate RUL
    df['RUL'] = df['max_cycle'] - df['time_cycles']

    # Drop temporary column
    df = df.drop('max_cycle', axis=1)

    return df


def get_dataset_info():
    """
    Print information about the 4 NASA C-MAPSS sub-datasets
    """
    info = """
    NASA C-MAPSS Dataset Variants:

    FD001:
        - Train: 100 engines
        - Test: 100 engines
        - Conditions: Sea level
        - Fault Modes: HPC Degradation

    FD002:
        - Train: 260 engines
        - Test: 259 engines
        - Conditions: Six different operational conditions
        - Fault Modes: HPC Degradation

    FD003:
        - Train: 100 engines
        - Test: 100 engines
        - Conditions: Sea level
        - Fault Modes: HPC & Fan Degradation

    FD004:
        - Train: 249 engines
        - Test: 248 engines
        - Conditions: Six different operational conditions
        - Fault Modes: HPC & Fan Degradation

    Recommendation: Start with FD001 (simplest), then progress to FD004 (most complex)
    """
    print(info)


if __name__ == "__main__":
    # Print dataset information
    get_dataset_info()

    # Download and extract dataset
    print("\n" + "="*60)
    print("DOWNLOADING DATASET")
    print("="*60)

    zip_path = download_dataset()

    if zip_path and os.path.exists(zip_path):
        extract_dataset(zip_path)

    # Try to load FD001 as example
    print("\n" + "="*60)
    print("LOADING SAMPLE DATASET (FD001)")
    print("="*60)

    try:
        train_df, test_df, rul_df = load_data('FD001')

        # Add RUL to training data
        train_df = add_rul_column(train_df)

        print("\nTraining Data Sample:")
        print(train_df.head())

        print("\nTraining Data Info:")
        print(train_df.info())

    except FileNotFoundError:
        print("\nDataset files not found. Please download manually:")
        print("https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/")
