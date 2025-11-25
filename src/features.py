"""
Feature Engineering for Predictive Maintenance

This module creates advanced features from raw sensor data:
- Rolling statistics (mean, std, min, max)
- Lag features
- Degradation indicators
- Rate of change features
"""

import pandas as pd
import numpy as np
from tqdm import tqdm


def add_rolling_features(df, window_sizes=[5, 10, 20], sensor_cols=None):
    """
    Add rolling window statistics for sensor readings

    Args:
        df: Input DataFrame
        window_sizes: List of window sizes to compute
        sensor_cols: List of sensor columns (if None, auto-detect)

    Returns:
        DataFrame with added rolling features
    """
    if sensor_cols is None:
        sensor_cols = [col for col in df.columns if col.startswith('sensor_')]

    print(f"Adding rolling features for {len(sensor_cols)} sensors...")

    # Sort by unit and time
    df = df.sort_values(['unit_number', 'time_cycles'])

    for window in window_sizes:
        print(f"  Computing rolling statistics with window={window}...")

        for sensor in tqdm(sensor_cols, desc=f"Window {window}"):
            # Rolling mean
            df[f'{sensor}_rolling_mean_{window}'] = df.groupby('unit_number')[sensor].transform(
                lambda x: x.rolling(window=window, min_periods=1).mean()
            )

            # Rolling standard deviation
            df[f'{sensor}_rolling_std_{window}'] = df.groupby('unit_number')[sensor].transform(
                lambda x: x.rolling(window=window, min_periods=1).std()
            )

            # Rolling min
            df[f'{sensor}_rolling_min_{window}'] = df.groupby('unit_number')[sensor].transform(
                lambda x: x.rolling(window=window, min_periods=1).min()
            )

            # Rolling max
            df[f'{sensor}_rolling_max_{window}'] = df.groupby('unit_number')[sensor].transform(
                lambda x: x.rolling(window=window, min_periods=1).max()
            )

    # Fill any NaN values with 0
    df = df.fillna(0)

    print(f"Added {len([col for col in df.columns if 'rolling' in col])} rolling features")

    return df


def add_lag_features(df, lags=[1, 2, 5], sensor_cols=None):
    """
    Add lagged values of sensor readings

    This captures what the sensor values were N cycles ago

    Args:
        df: Input DataFrame
        lags: List of lag periods
        sensor_cols: List of sensor columns

    Returns:
        DataFrame with added lag features
    """
    if sensor_cols is None:
        sensor_cols = [col for col in df.columns if col.startswith('sensor_')]

    print(f"Adding lag features for {len(sensor_cols)} sensors...")

    # Sort by unit and time
    df = df.sort_values(['unit_number', 'time_cycles'])

    for lag in lags:
        print(f"  Adding lag={lag} features...")

        for sensor in tqdm(sensor_cols, desc=f"Lag {lag}"):
            df[f'{sensor}_lag_{lag}'] = df.groupby('unit_number')[sensor].shift(lag)

    # Fill NaN values (at the beginning of each sequence) with 0
    df = df.fillna(0)

    print(f"Added {len([col for col in df.columns if 'lag_' in col])} lag features")

    return df


def add_rate_of_change(df, sensor_cols=None):
    """
    Calculate rate of change (derivative) for sensor readings

    This shows how fast sensors are changing, which indicates degradation

    Args:
        df: Input DataFrame
        sensor_cols: List of sensor columns

    Returns:
        DataFrame with rate of change features
    """
    if sensor_cols is None:
        sensor_cols = [col for col in df.columns if col.startswith('sensor_') and 'lag' not in col and 'rolling' not in col]

    print(f"Adding rate of change features for {len(sensor_cols)} sensors...")

    # Sort by unit and time
    df = df.sort_values(['unit_number', 'time_cycles'])

    for sensor in tqdm(sensor_cols, desc="Rate of change"):
        # Difference from previous cycle
        df[f'{sensor}_diff'] = df.groupby('unit_number')[sensor].diff()

        # Rate of change over last 5 cycles
        df[f'{sensor}_rate_5'] = df.groupby('unit_number')[sensor].transform(
            lambda x: x.diff(5) / 5
        )

    # Fill NaN with 0
    df = df.fillna(0)

    print(f"Added {len([col for col in df.columns if '_diff' in col or '_rate_' in col])} rate of change features")

    return df


def add_degradation_indicators(df, sensor_cols=None):
    """
    Create degradation indicator features

    Compare current values to early-life baseline to detect degradation

    Args:
        df: Input DataFrame
        sensor_cols: List of sensor columns

    Returns:
        DataFrame with degradation indicators
    """
    if sensor_cols is None:
        sensor_cols = [col for col in df.columns if col.startswith('sensor_') and 'lag' not in col and 'rolling' not in col and 'diff' not in col and 'rate' not in col]

    print(f"Adding degradation indicators for {len(sensor_cols)} sensors...")

    # Sort by unit and time
    df = df.sort_values(['unit_number', 'time_cycles'])

    for sensor in tqdm(sensor_cols, desc="Degradation indicators"):
        # Calculate baseline (average of first 5 cycles)
        baseline = df[df['time_cycles'] <= 5].groupby('unit_number')[sensor].transform('mean')
        df[f'{sensor}_baseline'] = df.groupby('unit_number')[sensor].transform(
            lambda x: x.iloc[:5].mean() if len(x) >= 5 else x.mean()
        )

        # Deviation from baseline
        df[f'{sensor}_deviation'] = df[sensor] - df[f'{sensor}_baseline']

        # Cumulative deviation
        df[f'{sensor}_cumulative_dev'] = df.groupby('unit_number')[f'{sensor}_deviation'].cumsum()

        # Drop temporary baseline column
        df = df.drop(columns=[f'{sensor}_baseline'])

    # Fill NaN with 0
    df = df.fillna(0)

    print(f"Added {len([col for col in df.columns if 'deviation' in col])} degradation indicators")

    return df


def add_statistical_features(df, sensor_cols=None):
    """
    Add statistical features across sensors

    Args:
        df: Input DataFrame
        sensor_cols: List of sensor columns

    Returns:
        DataFrame with statistical features
    """
    if sensor_cols is None:
        # Get only original sensor columns (not engineered ones)
        sensor_cols = [col for col in df.columns if col.startswith('sensor_') and '_' not in col[7:]]

    print(f"Adding statistical features across sensors...")

    # Mean across all sensors
    df['sensors_mean'] = df[sensor_cols].mean(axis=1)

    # Standard deviation across sensors
    df['sensors_std'] = df[sensor_cols].std(axis=1)

    # Min and max across sensors
    df['sensors_min'] = df[sensor_cols].min(axis=1)
    df['sensors_max'] = df[sensor_cols].max(axis=1)

    # Range
    df['sensors_range'] = df['sensors_max'] - df['sensors_min']

    print("Added 5 statistical features across sensors")

    return df


def engineer_all_features(df, include_rolling=True, include_lag=True,
                          include_rate=True, include_degradation=True,
                          include_stats=True):
    """
    Apply all feature engineering steps

    Args:
        df: Input DataFrame
        include_rolling: Add rolling statistics
        include_lag: Add lag features
        include_rate: Add rate of change
        include_degradation: Add degradation indicators
        include_stats: Add statistical features

    Returns:
        DataFrame with all engineered features
    """
    print("\n" + "="*60)
    print("FEATURE ENGINEERING PIPELINE")
    print("="*60 + "\n")

    original_features = len(df.columns)

    # Get original sensor columns
    sensor_cols = [col for col in df.columns if col.startswith('sensor_')]
    print(f"Starting with {len(sensor_cols)} sensor columns")

    if include_rolling:
        df = add_rolling_features(df, window_sizes=[5, 10], sensor_cols=sensor_cols)

    if include_lag:
        df = add_lag_features(df, lags=[1, 2], sensor_cols=sensor_cols)

    if include_rate:
        df = add_rate_of_change(df, sensor_cols=sensor_cols)

    if include_degradation:
        df = add_degradation_indicators(df, sensor_cols=sensor_cols)

    if include_stats:
        df = add_statistical_features(df, sensor_cols=sensor_cols)

    new_features = len(df.columns) - original_features

    print("\n" + "="*60)
    print("FEATURE ENGINEERING COMPLETE")
    print("="*60)
    print(f"Original features: {original_features}")
    print(f"New features added: {new_features}")
    print(f"Total features: {len(df.columns)}")

    return df


def create_sequences(df, sequence_length=50, feature_cols=None, target_col='RUL'):
    """
    Create sequences for LSTM model

    Args:
        df: Input DataFrame
        sequence_length: Length of each sequence
        feature_cols: List of feature columns
        target_col: Target column name

    Returns:
        X: Array of sequences (samples, timesteps, features)
        y: Array of targets
        unit_numbers: Array of unit numbers for tracking
    """
    if feature_cols is None:
        # Get all numeric columns except identifiers and target
        feature_cols = [col for col in df.columns
                       if col not in ['unit_number', 'time_cycles', target_col]]

    print(f"\nCreating sequences with length={sequence_length}")
    print(f"Using {len(feature_cols)} features")

    X, y, units = [], [], []

    # Sort by unit and time
    df = df.sort_values(['unit_number', 'time_cycles'])

    # Group by engine
    for unit_id, unit_df in tqdm(df.groupby('unit_number'), desc="Creating sequences"):
        # Get values
        values = unit_df[feature_cols].values
        targets = unit_df[target_col].values

        # Create sequences
        for i in range(len(values) - sequence_length + 1):
            X.append(values[i:i+sequence_length])
            y.append(targets[i+sequence_length-1])  # Target is RUL at last timestep
            units.append(unit_id)

    X = np.array(X)
    y = np.array(y)
    units = np.array(units)

    print(f"Created {len(X)} sequences")
    print(f"Shape: {X.shape} (samples, timesteps, features)")

    return X, y, units


if __name__ == "__main__":
    """
    Example usage of feature engineering
    """
    from data_loader import load_data, add_rul_column
    from preprocessing import remove_constant_features, clip_rul

    print("Loading dataset...")
    train_df, test_df, rul_df = load_data('FD001')

    # Add RUL
    train_df = add_rul_column(train_df)

    # Remove constant features
    train_df = remove_constant_features(train_df)

    # Clip RUL
    train_df = clip_rul(train_df, max_rul=125)

    # Engineer features (use subset for speed in example)
    print("\n" + "="*60)
    print("Running feature engineering on sample data...")
    print("="*60)

    # Take first 5 engines for quick example
    sample_df = train_df[train_df['unit_number'].isin(range(1, 6))]

    # Apply feature engineering
    engineered_df = engineer_all_features(
        sample_df,
        include_rolling=True,
        include_lag=True,
        include_rate=True,
        include_degradation=True,
        include_stats=True
    )

    print("\nSample of engineered features:")
    print(engineered_df.head())

    print("\nFeature columns:")
    for col in engineered_df.columns:
        print(f"  - {col}")
