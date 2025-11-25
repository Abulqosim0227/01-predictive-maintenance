"""
Utility Functions and Evaluation Metrics for Predictive Maintenance
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def nasa_score(y_true, y_pred):
    """
    NASA scoring function for RUL prediction

    This custom metric penalizes late predictions more heavily than early predictions:
    - Early prediction (predicted > actual): Linear penalty
    - Late prediction (predicted < actual): Exponential penalty

    This reflects real-world cost: predicting failure too late is catastrophic

    Args:
        y_true: True RUL values
        y_pred: Predicted RUL values

    Returns:
        Score (lower is better)
    """
    diff = y_pred - y_true
    score = 0

    for d in diff:
        if d < 0:  # Late prediction (predicted failure too late)
            score += np.exp(-d / 13) - 1
        else:  # Early prediction (predicted failure too early)
            score += np.exp(d / 10) - 1

    return score


def evaluate_predictions(y_true, y_pred, model_name='Model'):
    """
    Comprehensive evaluation of RUL predictions

    Args:
        y_true: True RUL values
        y_pred: Predicted RUL values
        model_name: Name of the model for display

    Returns:
        Dictionary of metrics
    """
    # Calculate metrics
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    nasa = nasa_score(y_true, y_pred)

    # Mean percentage error
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1))) * 100  # +1 to avoid division by zero

    metrics = {
        'RMSE': rmse,
        'MAE': mae,
        'R2': r2,
        'NASA_Score': nasa,
        'MAPE': mape
    }

    # Print results
    print(f"\n{'='*60}")
    print(f"Evaluation Results: {model_name}")
    print(f"{'='*60}")
    print(f"RMSE (Root Mean Square Error): {rmse:.2f}")
    print(f"MAE (Mean Absolute Error):     {mae:.2f}")
    print(f"R² Score:                      {r2:.4f}")
    print(f"NASA Score:                    {nasa:.2f}")
    print(f"MAPE (Mean Abs % Error):       {mape:.2f}%")
    print(f"{'='*60}\n")

    return metrics


def plot_predictions(y_true, y_pred, model_name='Model', sample_size=500):
    """
    Visualize prediction results

    Args:
        y_true: True RUL values
        y_pred: Predicted RUL values
        model_name: Name of model for title
        sample_size: Number of samples to plot (for readability)
    """
    # Sample if too many points
    if len(y_true) > sample_size:
        indices = np.random.choice(len(y_true), sample_size, replace=False)
        y_true_plot = y_true[indices]
        y_pred_plot = y_pred[indices]
    else:
        y_true_plot = y_true
        y_pred_plot = y_pred

    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    # 1. Predicted vs Actual scatter plot
    axes[0, 0].scatter(y_true_plot, y_pred_plot, alpha=0.5, s=20)
    axes[0, 0].plot([y_true.min(), y_true.max()],
                    [y_true.min(), y_true.max()],
                    'r--', lw=2, label='Perfect Prediction')
    axes[0, 0].set_xlabel('True RUL')
    axes[0, 0].set_ylabel('Predicted RUL')
    axes[0, 0].set_title(f'{model_name}: Predicted vs Actual RUL')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # 2. Residual plot
    residuals = y_pred - y_true
    axes[0, 1].scatter(y_true_plot, residuals[indices] if len(y_true) > sample_size else residuals,
                       alpha=0.5, s=20)
    axes[0, 1].axhline(y=0, color='r', linestyle='--', lw=2)
    axes[0, 1].set_xlabel('True RUL')
    axes[0, 1].set_ylabel('Residual (Predicted - True)')
    axes[0, 1].set_title('Residual Plot')
    axes[0, 1].grid(True, alpha=0.3)

    # 3. Distribution of errors
    axes[1, 0].hist(residuals, bins=50, edgecolor='black', alpha=0.7)
    axes[1, 0].axvline(x=0, color='r', linestyle='--', lw=2)
    axes[1, 0].set_xlabel('Prediction Error (Predicted - True)')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_title('Distribution of Prediction Errors')
    axes[1, 0].grid(True, alpha=0.3)

    # 4. Sample predictions over index
    sample_indices = np.arange(min(200, len(y_true)))
    axes[1, 1].plot(sample_indices, y_true[:len(sample_indices)], 'b-', label='True RUL', linewidth=2)
    axes[1, 1].plot(sample_indices, y_pred[:len(sample_indices)], 'r--', label='Predicted RUL', linewidth=2)
    axes[1, 1].set_xlabel('Sample Index')
    axes[1, 1].set_ylabel('RUL')
    axes[1, 1].set_title('Sample of Predictions (First 200 points)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def plot_engine_prediction(df, engine_id, y_true, y_pred, model_name='Model'):
    """
    Plot prediction for a specific engine over its lifecycle

    Args:
        df: DataFrame with unit_number and time_cycles
        engine_id: ID of engine to plot
        y_true: True RUL values
        y_pred: Predicted RUL values
        model_name: Model name for title
    """
    # Get data for specific engine
    engine_mask = df['unit_number'] == engine_id
    engine_cycles = df[engine_mask]['time_cycles'].values
    engine_true = y_true[engine_mask]
    engine_pred = y_pred[engine_mask]

    plt.figure(figsize=(12, 6))
    plt.plot(engine_cycles, engine_true, 'b-', label='True RUL', linewidth=2)
    plt.plot(engine_cycles, engine_pred, 'r--', label='Predicted RUL', linewidth=2)
    plt.fill_between(engine_cycles, engine_pred - 10, engine_pred + 10,
                     alpha=0.2, color='red', label='±10 cycles uncertainty')
    plt.xlabel('Time Cycles')
    plt.ylabel('Remaining Useful Life (RUL)')
    plt.title(f'{model_name}: RUL Prediction for Engine {engine_id}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()


def compare_models(results_dict):
    """
    Compare multiple models side by side

    Args:
        results_dict: Dictionary mapping model names to their metrics dictionaries
    """
    df = pd.DataFrame(results_dict).T
    df = df[['RMSE', 'MAE', 'R2', 'NASA_Score', 'MAPE']]

    print("\n" + "="*80)
    print("MODEL COMPARISON")
    print("="*80)
    print(df.to_string())
    print("="*80)

    # Visualize comparison
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    metrics_to_plot = ['RMSE', 'MAE', 'NASA_Score']

    for idx, metric in enumerate(metrics_to_plot):
        df[metric].plot(kind='bar', ax=axes[idx], color='skyblue', edgecolor='black')
        axes[idx].set_title(f'{metric} Comparison')
        axes[idx].set_ylabel(metric)
        axes[idx].set_xlabel('Model')
        axes[idx].grid(True, alpha=0.3)
        axes[idx].tick_params(axis='x', rotation=45)

    plt.tight_layout()
    plt.show()

    return df


def predict_maintenance_window(rul_pred, threshold=30, buffer=10):
    """
    Determine maintenance window based on predicted RUL

    Args:
        rul_pred: Predicted RUL value
        threshold: RUL threshold below which maintenance is recommended
        buffer: Safety buffer (days/cycles)

    Returns:
        Dictionary with maintenance recommendation
    """
    if rul_pred > threshold + buffer:
        status = "Healthy"
        action = "Continue normal operation"
        urgency = "Low"
    elif rul_pred > threshold:
        status = "Monitor"
        action = "Schedule maintenance soon"
        urgency = "Medium"
    else:
        status = "Critical"
        action = "Immediate maintenance required"
        urgency = "High"

    return {
        'predicted_rul': rul_pred,
        'status': status,
        'action': action,
        'urgency': urgency,
        'days_until_maintenance': max(0, rul_pred - buffer)
    }


def create_maintenance_schedule(df, predictions, threshold=30):
    """
    Create maintenance schedule for all engines

    Args:
        df: DataFrame with unit_number
        predictions: Array of RUL predictions
        threshold: RUL threshold for maintenance

    Returns:
        DataFrame with maintenance schedule
    """
    schedule = []

    for unit_id in df['unit_number'].unique():
        unit_mask = df['unit_number'] == unit_id
        unit_pred = predictions[unit_mask]

        if len(unit_pred) > 0:
            current_rul = unit_pred[-1]  # Most recent prediction
            recommendation = predict_maintenance_window(current_rul, threshold)

            schedule.append({
                'unit_number': unit_id,
                'predicted_rul': recommendation['predicted_rul'],
                'status': recommendation['status'],
                'urgency': recommendation['urgency'],
                'action': recommendation['action']
            })

    schedule_df = pd.DataFrame(schedule)
    schedule_df = schedule_df.sort_values('predicted_rul')

    return schedule_df


if __name__ == "__main__":
    """
    Example usage of utility functions
    """
    # Simulate some predictions
    np.random.seed(42)
    n_samples = 1000

    y_true = np.random.uniform(0, 150, n_samples)
    y_pred = y_true + np.random.normal(0, 10, n_samples)  # Add noise

    # Evaluate
    metrics = evaluate_predictions(y_true, y_pred, model_name='Example Model')

    # Plot
    plot_predictions(y_true, y_pred, model_name='Example Model')

    # Maintenance recommendation example
    print("\nMaintenance Recommendations:")
    for rul in [100, 35, 15]:
        rec = predict_maintenance_window(rul)
        print(f"\nRUL={rul}: {rec}")
