"""
Interactive Tutorial: Understanding Predictive Maintenance Concepts
Run this file to see examples and visualizations
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

print("="*80)
print("TUTORIAL: Understanding Predictive Maintenance")
print("="*80)

# ============================================================================
# EXAMPLE 1: What is RUL (Remaining Useful Life)?
# ============================================================================

print("\n" + "="*80)
print("EXAMPLE 1: Understanding RUL")
print("="*80)

print("\nImagine an engine that will fail at cycle 192:")
print()

# Create sample data for one engine
engine_lifecycle = 192
cycles = [1, 50, 100, 150, 180, 190, 191, 192]

print(f"{'Cycle':<10} {'RUL Formula':<30} {'RUL Value':<15} {'Status'}")
print("-" * 80)

for cycle in cycles:
    rul = engine_lifecycle - cycle
    formula = f"{engine_lifecycle} - {cycle}"

    if rul > 100:
        status = "✅ HEALTHY"
    elif rul > 30:
        status = "⚠️  MONITOR"
    elif rul > 0:
        status = "🚨 CRITICAL - Maintenance Needed!"
    else:
        status = "💥 FAILED"

    print(f"{cycle:<10} {formula:<30} {rul:<15} {status}")

# ============================================================================
# EXAMPLE 2: Sensor Degradation Over Time
# ============================================================================

print("\n" + "="*80)
print("EXAMPLE 2: How Sensors Change as Engine Degrades")
print("="*80)

# Simulate sensor readings for a degrading engine
np.random.seed(42)
total_cycles = 200

# Create realistic sensor degradation patterns
cycles_array = np.arange(1, total_cycles + 1)

# Sensor 1: Temperature - increases as engine degrades
sensor_1_baseline = 518.67
sensor_1_degradation = (cycles_array / total_cycles) * 15  # Increases 15 degrees
sensor_1_noise = np.random.normal(0, 1, total_cycles)
sensor_1 = sensor_1_baseline + sensor_1_degradation + sensor_1_noise

# Sensor 2: Pressure - decreases as engine degrades
sensor_2_baseline = 642.0
sensor_2_degradation = -(cycles_array / total_cycles) * 20  # Decreases 20 units
sensor_2_noise = np.random.normal(0, 2, total_cycles)
sensor_2 = sensor_2_baseline + sensor_2_degradation + sensor_2_noise

# Sensor 3: Vibration - increases rapidly near failure
sensor_3_baseline = 100.0
sensor_3_degradation = np.exp(cycles_array / total_cycles * 2) - 1  # Exponential increase
sensor_3_noise = np.random.normal(0, 5, total_cycles)
sensor_3 = sensor_3_baseline + sensor_3_degradation + sensor_3_noise

print("\nSensor values at different lifecycle stages:")
print(f"\n{'Cycle':<10} {'RUL':<10} {'Temp':<15} {'Pressure':<15} {'Vibration':<15}")
print("-" * 70)

sample_cycles = [1, 50, 100, 150, 180, 195, 199]
for cycle in sample_cycles:
    idx = cycle - 1
    rul = total_cycles - cycle
    print(f"{cycle:<10} {rul:<10} {sensor_1[idx]:<15.2f} {sensor_2[idx]:<15.2f} {sensor_3[idx]:<15.2f}")

print("\n📊 Notice how:")
print("  • Temperature INCREASES over time (degradation)")
print("  • Pressure DECREASES over time (degradation)")
print("  • Vibration INCREASES rapidly near failure")

# Visualize sensor degradation
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.plot(cycles_array, sensor_1, linewidth=2)
plt.axvline(x=150, color='orange', linestyle='--', label='Warning Zone', alpha=0.7)
plt.axvline(x=180, color='red', linestyle='--', label='Critical Zone', alpha=0.7)
plt.xlabel('Time Cycles')
plt.ylabel('Temperature (°F)')
plt.title('Sensor 1: Temperature Increases Over Time')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 3, 2)
plt.plot(cycles_array, sensor_2, linewidth=2, color='green')
plt.axvline(x=150, color='orange', linestyle='--', label='Warning Zone', alpha=0.7)
plt.axvline(x=180, color='red', linestyle='--', label='Critical Zone', alpha=0.7)
plt.xlabel('Time Cycles')
plt.ylabel('Pressure (PSI)')
plt.title('Sensor 2: Pressure Decreases Over Time')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 3, 3)
plt.plot(cycles_array, sensor_3, linewidth=2, color='red')
plt.axvline(x=150, color='orange', linestyle='--', label='Warning Zone', alpha=0.7)
plt.axvline(x=180, color='red', linestyle='--', label='Critical Zone', alpha=0.7)
plt.xlabel('Time Cycles')
plt.ylabel('Vibration')
plt.title('Sensor 3: Vibration Spikes Near Failure')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('01-predictive-maintenance/sensor_degradation_example.png', dpi=150)
print("\n✅ Visualization saved to: sensor_degradation_example.png")

# ============================================================================
# EXAMPLE 3: Feature Engineering Concepts
# ============================================================================

print("\n" + "="*80)
print("EXAMPLE 3: Feature Engineering - Creating New Features from Raw Data")
print("="*80)

# Take a sample of sensor readings
sample_size = 10
sample_data = pd.DataFrame({
    'cycle': np.arange(1, sample_size + 1),
    'temperature': sensor_1[:sample_size]
})

print("\nRaw Data (Temperature Sensor):")
print(sample_data.to_string(index=False))

# 1. Rolling Mean (5-cycle average)
sample_data['rolling_mean_5'] = sample_data['temperature'].rolling(window=5, min_periods=1).mean()

# 2. Lag Feature (previous cycle value)
sample_data['lag_1'] = sample_data['temperature'].shift(1).fillna(0)

# 3. Rate of Change
sample_data['rate_of_change'] = sample_data['temperature'].diff().fillna(0)

# 4. Deviation from baseline
baseline = sample_data['temperature'].iloc[:3].mean()
sample_data['deviation_from_baseline'] = sample_data['temperature'] - baseline

print("\n\nAfter Feature Engineering:")
print(sample_data.to_string(index=False))

print("\n📊 New Features Explained:")
print("\n1. ROLLING MEAN (5 cycles):")
print("   - Smooths out noise by averaging last 5 values")
print("   - Helps identify trends")
print(f"   - Example: At cycle 5, rolling_mean_5 = average of cycles 1-5")

print("\n2. LAG FEATURE (previous value):")
print("   - What was the temperature 1 cycle ago?")
print("   - Gives model historical context")

print("\n3. RATE OF CHANGE:")
print("   - How much did temperature change from last cycle?")
print("   - Positive = increasing, Negative = decreasing")
print("   - Large changes indicate rapid degradation")

print("\n4. DEVIATION FROM BASELINE:")
print(f"   - Baseline (healthy state) = {baseline:.2f}")
print("   - Shows how far from 'normal' we've drifted")
print("   - Larger deviation = more degraded")

# ============================================================================
# EXAMPLE 4: Prediction & Maintenance Decisions
# ============================================================================

print("\n" + "="*80)
print("EXAMPLE 4: Making Maintenance Decisions")
print("="*80)

# Simulate predictions for different engines
engines = [
    {'id': 1, 'true_rul': 100, 'predicted_rul': 95},
    {'id': 2, 'true_rul': 45, 'predicted_rul': 42},
    {'id': 3, 'true_rul': 15, 'predicted_rul': 18},
    {'id': 4, 'true_rul': 5, 'predicted_rul': 3},
]

print(f"\n{'Engine':<10} {'True RUL':<12} {'Predicted RUL':<15} {'Decision':<30} {'Urgency'}")
print("-" * 90)

for engine in engines:
    predicted = engine['predicted_rul']

    if predicted > 50:
        decision = "Continue normal operation"
        urgency = "🟢 LOW"
    elif predicted > 30:
        decision = "Schedule maintenance soon"
        urgency = "🟡 MEDIUM"
    elif predicted > 10:
        decision = "Prepare for maintenance"
        urgency = "🟠 HIGH"
    else:
        decision = "IMMEDIATE maintenance required"
        urgency = "🔴 CRITICAL"

    print(f"{engine['id']:<10} {engine['true_rul']:<12} {engine['predicted_rul']:<15} {decision:<30} {urgency}")

# ============================================================================
# EXAMPLE 5: Model Evaluation Metrics
# ============================================================================

print("\n" + "="*80)
print("EXAMPLE 5: Understanding Evaluation Metrics")
print("="*80)

# Simulate predictions
np.random.seed(42)
n_predictions = 5

true_rul = np.array([100, 50, 30, 15, 5])
predicted_rul = np.array([95, 48, 28, 18, 3])

print(f"\n{'True RUL':<12} {'Predicted':<12} {'Error':<12} {'Squared Error':<15} {'Abs Error'}")
print("-" * 70)

squared_errors = []
abs_errors = []

for true, pred in zip(true_rul, predicted_rul):
    error = pred - true
    squared_error = error ** 2
    abs_error = abs(error)

    squared_errors.append(squared_error)
    abs_errors.append(abs_error)

    print(f"{true:<12} {pred:<12} {error:<12} {squared_error:<15} {abs_error}")

# Calculate metrics
rmse = np.sqrt(np.mean(squared_errors))
mae = np.mean(abs_errors)

print(f"\n📊 METRICS:")
print(f"   RMSE (Root Mean Square Error) = √(mean of squared errors)")
print(f"        = √({np.mean(squared_errors):.2f})")
print(f"        = {rmse:.2f}")
print(f"\n   MAE (Mean Absolute Error) = mean of absolute errors")
print(f"       = {mae:.2f}")

print("\n💡 INTERPRETATION:")
print(f"   • On average, our predictions are off by {mae:.1f} cycles")
print(f"   • RMSE penalizes large errors more heavily")

# NASA Score
print("\n" + "="*80)
print("EXAMPLE 6: Why NASA Score Matters")
print("="*80)

scenarios = [
    {'name': 'Perfect Prediction', 'true': 30, 'predicted': 30},
    {'name': 'Early Prediction (Safe)', 'true': 30, 'predicted': 35},
    {'name': 'Late Prediction (DANGEROUS)', 'true': 30, 'predicted': 25},
]

print(f"\n{'Scenario':<30} {'True RUL':<12} {'Predicted':<12} {'Penalty':<12} {'Risk'}")
print("-" * 90)

for scenario in scenarios:
    true = scenario['true']
    pred = scenario['predicted']
    diff = pred - true

    if diff == 0:
        penalty = 0
        risk = "✅ Perfect"
    elif diff > 0:
        penalty = np.exp(diff / 10) - 1
        risk = "⚠️  Early (wasteful maintenance)"
    else:
        penalty = np.exp(-diff / 13) - 1
        risk = "🚨 Late (catastrophic failure!)"

    print(f"{scenario['name']:<30} {true:<12} {pred:<12} {penalty:<12.2f} {risk}")

print("\n💡 KEY INSIGHT:")
print("   • Predicting failure TOO LATE is much worse than too early")
print("   • Late prediction → exponential penalty")
print("   • Early prediction → linear penalty")
print("   • This reflects real-world costs: missed failures = disasters")

print("\n" + "="*80)
print("END OF TUTORIAL")
print("="*80)

plt.show()
