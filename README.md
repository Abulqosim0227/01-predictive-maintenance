# Predictive Maintenance for IoT Devices

## Project Overview

This project builds a predictive maintenance system that forecasts equipment failures before they occur, using sensor data from turbofan engines.

### Business Problem
- **Challenge:** Unexpected equipment failures cost companies millions in downtime and repairs
- **Solution:** Predict Remaining Useful Life (RUL) using IoT sensor data
- **Impact:** Proactive maintenance scheduling reduces costs and prevents catastrophic failures

## Dataset: NASA C-MAPSS

**Source:** NASA's Commercial Modular Aero-Propulsion System Simulation

**Description:**
- Turbofan engine degradation simulation data
- Multiple sensors monitoring temperature, pressure, RPM, etc.
- Run-to-failure sequences for training
- 4 different sub-datasets with varying complexity

**Features:**
- 21 sensor measurements
- 3 operational settings
- Time-series data with multiple engines
- Each engine runs until failure

## Technical Approach

### 1. Data Exploration & Preprocessing
- Load and understand sensor readings
- Visualize degradation patterns
- Handle missing values and outliers
- Normalize sensor data

### 2. Feature Engineering
- **Rolling Statistics:** Moving averages, standard deviations
- **Degradation Indicators:** Rate of change in sensor readings
- **Lag Features:** Previous timestep values
- **RUL Target:** Calculate remaining useful life for each timestep

### 3. Modeling Approaches

#### Model 1: XGBoost (Baseline)
- Gradient boosting on engineered features
- Fast training, good interpretability
- Handles tabular data well

#### Model 2: LSTM Neural Network
- Captures temporal dependencies
- Processes sequences of sensor readings
- Better for long-term patterns

#### Model 3: Anomaly Detection
- Isolation Forest or Autoencoder
- Identifies unusual sensor patterns
- Early warning system

### 4. Evaluation Metrics
- **RMSE (Root Mean Square Error):** Overall prediction accuracy
- **MAE (Mean Absolute Error):** Average prediction error
- **Score Function:** NASA's custom scoring (penalizes late predictions more)

### 5. Dashboard & Visualization
- Real-time equipment health monitoring
- Predicted failure timeline
- Maintenance schedule recommendations
- Alert system for critical equipment

## Project Structure

```
01-predictive-maintenance/
├── data/
│   ├── raw/              # Original NASA C-MAPSS data
│   └── processed/        # Cleaned and engineered features
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_xgboost_model.ipynb
│   └── 04_lstm_model.ipynb
├── src/
│   ├── data_loader.py    # Download and load dataset
│   ├── preprocessing.py  # Data cleaning and normalization
│   ├── features.py       # Feature engineering functions
│   ├── models.py         # Model definitions
│   └── utils.py          # Helper functions
├── models/
│   ├── xgboost_model.pkl
│   └── lstm_model.h5
├── dashboard/
│   └── app.py            # Streamlit dashboard
├── requirements.txt
└── README.md
```

## Getting Started

### 1. Environment Setup
```bash
cd 01-predictive-maintenance
pip install -r requirements.txt
```

### 2. Download Dataset
```bash
python src/data_loader.py
```

### 3. Run Notebooks (in order)
- Start with data exploration
- Engineer features
- Train models
- Evaluate and compare

### 4. Launch Dashboard
```bash
streamlit run dashboard/app.py
```

## Learning Objectives

By completing this project, you'll learn:
- Time-series data preprocessing
- Feature engineering for sensor data
- Building LSTM models for sequences
- Gradient boosting for predictive maintenance
- Anomaly detection techniques
- Creating interactive ML dashboards
- Model evaluation for time-series problems

## Next Steps & Enhancements

- [ ] Add real-time data streaming simulation
- [ ] Implement model monitoring and retraining
- [ ] Deploy as REST API using Flask/FastAPI
- [ ] Add explainability (SHAP values)
- [ ] Multi-step ahead forecasting
- [ ] Ensemble methods combining multiple models

## References

- [NASA C-MAPSS Dataset](https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/)
- [Predictive Maintenance Research Papers](https://scholar.google.com/)
- [LSTM for Time Series](https://colah.github.io/posts/2015-08-Understanding-LSTMs/)
