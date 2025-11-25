"""
Data Preprocessing for Predictive Maintenance

This module handles data cleaning, normalization, and preparation.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import warnings
warnings.filterwarnings('ignore')


def remove_constant_features(df, exclude_cols=['unit_number', 'time_cycles', 'RUL']):
    """
    Remove features that have constant values (no variance)

    Args:
        df: Input DataFrame
        exclude_cols: Columns to exclude from removal

    Returns:
        Cleaned DataFrame
    """
    # Get numeric columns excluding specified ones
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    cols_to_check = [col for col in numeric_cols if col not in exclude_cols]

    # Find columns with zero variance
    constant_cols = []
    for col in cols_to_check:
        if df[col].std() == 0:
            constant_cols.append(col)

    if constant_cols:
        print(f"Removing {len(constant_cols)} constant features: {constant_cols}")
        df = df.drop(columns=constant_cols)
    else:
        print("No constant features found.")

    return df


def normalize_features(train_df, test_df, method='minmax', exclude_cols=['unit_number', 'time_cycles', 'RUL']):
    """
    Normalize sensor features using specified method

    Args:
        train_df: Training DataFrame
        test_df: Test DataFrame
        method: 'minmax' or 'standard'
        exclude_cols: Columns to exclude from normalization

    Returns:
        Normalized train and test DataFrames
    """
    # Get columns to normalize
    numeric_cols = train_df.select_dtypes(include=[np.number]).columns
    cols_to_normalize = [col for col in numeric_cols if col not in exclude_cols]

    # Choose scaler
    if method == 'minmax':
        scaler = MinMaxScaler()
    elif method == 'standard':
        scaler = StandardScaler()
    else:
        raise ValueError("method must be 'minmax' or 'standard'")

    # Fit on training data only
    train_df[cols_to_normalize] = scaler.fit_transform(train_df[cols_to_normalize])

    # Transform test data
    test_df[cols_to_normalize] = scaler.transform(test_df[cols_to_normalize])

    print(f"Normalized {len(cols_to_normalize)} features using {method} scaling")

    return train_df, test_df, scaler


def clip_rul(df, max_rul=125):
    """
    Clip RUL values to a maximum threshold

    Rationale: Early in engine life, exact RUL is less important.
    What matters is whether it's "healthy" (RUL > threshold) or "degrading" (RUL < threshold)

    Args:
        df: DataFrame with 'RUL' column
        max_rul: Maximum RUL value

    Returns:
        DataFrame with clipped RUL
    """
    if 'RUL' in df.columns:
        df['RUL'] = df['RUL'].clip(upper=max_rul)
        print(f"Clipped RUL values to maximum of {max_rul}")
    return df


def prepare_train_test_split(train_df, val_split=0.2, random_state=42):
    """
    Split training data into train and validation sets

    Important: For time-series, we should split by engines, not randomly

    Args:
        train_df: Training DataFrame
        val_split: Proportion for validation
        random_state: Random seed

    Returns:
        train_df, val_df
    """
    # Get unique engines
    unique_engines = train_df['unit_number'].unique()
    np.random.seed(random_state)
    np.random.shuffle(unique_engines)

    # Split engines
    split_idx = int(len(unique_engines) * (1 - val_split))
    train_engines = unique_engines[:split_idx]
    val_engines = unique_engines[split_idx:]

    # Create splits
    train_set = train_df[train_df['unit_number'].isin(train_engines)]
    val_set = train_df[train_df['unit_number'].isin(val_engines)]

    print(f"Training engines: {len(train_engines)}")
    print(f"Validation engines: {len(val_engines)}")
    print(f"Training samples: {len(train_set)}")
    print(f"Validation samples: {len(val_set)}")

    return train_set, val_set


def get_sensor_columns(df):
    """
    Get list of sensor column names

    Returns:
        List of sensor column names
    """
    sensor_cols = [col for col in df.columns if col.startswith('sensor_')]
    return sensor_cols


def get_setting_columns(df):
    """
    Get list of operational setting column names

    Returns:
        List of setting column names
    """
    setting_cols = [col for col in df.columns if col.startswith('setting_')]
    return setting_cols


def get_feature_columns(df, exclude_cols=['unit_number', 'time_cycles', 'RUL']):
    """
    Get all feature columns (sensors + settings)

    Args:
        df: Input DataFrame
        exclude_cols: Columns to exclude

    Returns:
        List of feature column names
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    feature_cols = [col for col in numeric_cols if col not in exclude_cols]
    return feature_cols


def check_data_quality(df, name='Dataset'):
    """
    Print data quality statistics

    Args:
        df: Input DataFrame
        name: Name of dataset for printing
    """
    print(f"\n{'='*60}")
    print(f"Data Quality Check: {name}")
    print(f"{'='*60}")

    print(f"\nShape: {df.shape}")
    print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

    # Missing values
    missing = df.isnull().sum()
    if missing.sum() > 0:
        print(f"\nMissing values:")
        print(missing[missing > 0])
    else:
        print("\nNo missing values found.")

    # Duplicates
    duplicates = df.duplicated().sum()
    print(f"\nDuplicate rows: {duplicates}")

    # Basic statistics
    print(f"\nBasic Statistics:")
    print(df.describe())


if __name__ == "__main__":
    """
    Example usage of preprocessing functions
    """
    from data_loader import load_data, add_rul_column

    print("Loading dataset...")
    train_df, test_df, rul_df = load_data('FD001')

    # Add RUL to training data
    train_df = add_rul_column(train_df)

    # Check data quality
    check_data_quality(train_df, "Raw Training Data")

    # Remove constant features
    train_df = remove_constant_features(train_df)

    # Clip RUL
    train_df = clip_rul(train_df, max_rul=125)

    # Normalize features
    train_df, test_df, scaler = normalize_features(train_df, test_df, method='minmax')

    # Split into train/val
    train_set, val_set = prepare_train_test_split(train_df, val_split=0.2)

    print("\n" + "="*60)
    print("PREPROCESSING COMPLETE")
    print("="*60)
    print(f"\nFinal feature columns: {len(get_feature_columns(train_set))}")
    print(f"Sensor columns: {len(get_sensor_columns(train_set))}")
    print(f"Setting columns: {len(get_setting_columns(train_set))}")
