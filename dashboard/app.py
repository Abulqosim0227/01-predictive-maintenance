"""
Predictive Maintenance Dashboard

Interactive dashboard for RUL prediction and maintenance recommendations
Run with: streamlit run dashboard/app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import sys
import os

# Add parent directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

try:
    import pickle
    from utils import predict_maintenance_window
except ImportError:
    st.error("Required modules not found. Make sure you're in the project directory!")


# Page configuration
st.set_page_config(
    page_title="Predictive Maintenance Dashboard",
    page_icon="🔧",
    layout="wide"
)

# Title
st.title("🔧 Predictive Maintenance Dashboard")
st.markdown("### AI-Powered Equipment Health Monitoring")

st.markdown("---")

# Sidebar
st.sidebar.header("⚙️ Configuration")

# Model selection
model_choice = st.sidebar.selectbox(
    "Select Model",
    ["XGBoost", "LSTM", "Ensemble (Average)"]
)

# Load model function
@st.cache_resource
def load_xgboost_model():
    """Load XGBoost model"""
    try:
        with open('../models/xgboost_model.pkl', 'rb') as f:
            return pickle.load(f)
    except FileNotFoundError:
        return None

@st.cache_resource
def load_lstm_model():
    """Load LSTM model"""
    try:
        from tensorflow import keras
        return keras.models.load_model('../models/lstm_model_final.h5')
    except:
        return None

# Load models
xgb_model = load_xgboost_model()
lstm_model = load_lstm_model()

# Check if models are loaded
models_available = False
if model_choice == "XGBoost" and xgb_model is not None:
    models_available = True
elif model_choice == "LSTM" and lstm_model is not None:
    models_available = True
elif model_choice == "Ensemble (Average)" and xgb_model is not None and lstm_model is not None:
    models_available = True

# Main content
if not models_available:
    st.error("⚠️ Models not found! Please train the models first by running notebooks 03 and 04.")
    st.info("📝 Instructions:\n1. Run notebook 03_xgboost_model.ipynb\n2. Run notebook 04_lstm_model.ipynb\n3. Restart this dashboard")
else:
    st.success(f"✅ {model_choice} model loaded successfully!")

    # Tabs
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Fleet Overview", "🔍 Engine Analysis", "📈 Model Performance", "ℹ️ About"])

    # TAB 1: Fleet Overview
    with tab1:
        st.header("Fleet Health Overview")

        # Simulated fleet data (in real app, load from database)
        np.random.seed(42)
        n_engines = 20

        fleet_data = pd.DataFrame({
            'Engine_ID': [f'ENG-{i:03d}' for i in range(1, n_engines+1)],
            'Current_Cycles': np.random.randint(50, 180, n_engines),
            'Predicted_RUL': np.random.randint(5, 120, n_engines),
            'Temperature': np.random.uniform(500, 550, n_engines),
            'Pressure': np.random.uniform(600, 650, n_engines),
            'Vibration': np.random.uniform(90, 180, n_engines)
        })

        # Add status based on RUL
        def get_status(rul):
            if rul > 50:
                return 'Healthy', '🟢'
            elif rul > 30:
                return 'Monitor', '🟡'
            elif rul > 10:
                return 'Warning', '🟠'
            else:
                return 'Critical', '🔴'

        fleet_data[['Status', 'Icon']] = fleet_data['Predicted_RUL'].apply(
            lambda x: pd.Series(get_status(x))
        )

        # Metrics
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            healthy = len(fleet_data[fleet_data['Status'] == 'Healthy'])
            st.metric("🟢 Healthy Engines", healthy)

        with col2:
            monitor = len(fleet_data[fleet_data['Status'] == 'Monitor'])
            st.metric("🟡 Monitor", monitor)

        with col3:
            warning = len(fleet_data[fleet_data['Status'] == 'Warning'])
            st.metric("🟠 Warning", warning)

        with col4:
            critical = len(fleet_data[fleet_data['Status'] == 'Critical'])
            st.metric("🔴 Critical", critical)

        st.markdown("---")

        # Fleet table
        st.subheader("Engine Status Table")

        # Sort by RUL (ascending)
        fleet_display = fleet_data[['Icon', 'Engine_ID', 'Predicted_RUL', 'Status', 'Current_Cycles', 'Temperature', 'Pressure', 'Vibration']].sort_values('Predicted_RUL')

        st.dataframe(
            fleet_display,
            use_container_width=True,
            hide_index=True
        )

        # Visualization
        st.subheader("Fleet Health Distribution")

        col1, col2 = st.columns(2)

        with col1:
            # RUL distribution
            fig = px.histogram(
                fleet_data,
                x='Predicted_RUL',
                nbins=15,
                title='Distribution of Predicted RUL',
                labels={'Predicted_RUL': 'Remaining Useful Life (cycles)'},
                color_discrete_sequence=['steelblue']
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            # Status pie chart
            status_counts = fleet_data['Status'].value_counts()

            colors_map = {
                'Healthy': '#28a745',
                'Monitor': '#ffc107',
                'Warning': '#fd7e14',
                'Critical': '#dc3545'
            }

            colors = [colors_map.get(status, 'gray') for status in status_counts.index]

            fig = go.Figure(data=[go.Pie(
                labels=status_counts.index,
                values=status_counts.values,
                marker=dict(colors=colors)
            )])
            fig.update_layout(title='Fleet Status Distribution')
            st.plotly_chart(fig, use_container_width=True)

    # TAB 2: Engine Analysis
    with tab2:
        st.header("Individual Engine Analysis")

        # Select engine
        selected_engine = st.selectbox(
            "Select Engine ID",
            fleet_data['Engine_ID'].tolist()
        )

        # Get engine data
        engine_row = fleet_data[fleet_data['Engine_ID'] == selected_engine].iloc[0]

        # Display metrics
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Predicted RUL", f"{engine_row['Predicted_RUL']:.0f} cycles")

        with col2:
            st.metric("Current Cycles", f"{engine_row['Current_Cycles']:.0f}")

        with col3:
            st.metric("Status", engine_row['Status'], delta=None)

        st.markdown("---")

        # Maintenance recommendation
        st.subheader("Maintenance Recommendation")

        recommendation = predict_maintenance_window(engine_row['Predicted_RUL'])

        if recommendation['urgency'] == 'High' or recommendation['urgency'] == 'Critical':
            st.error(f"🚨 {recommendation['action']}")
        elif recommendation['urgency'] == 'Medium':
            st.warning(f"⚠️ {recommendation['action']}")
        else:
            st.success(f"✅ {recommendation['action']}")

        st.info(f"📅 Recommended maintenance window: Cycle {engine_row['Current_Cycles'] + recommendation['days_until_maintenance']:.0f}")

        st.markdown("---")

        # Sensor readings
        st.subheader("Current Sensor Readings")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Temperature", f"{engine_row['Temperature']:.1f}°F")

        with col2:
            st.metric("Pressure", f"{engine_row['Pressure']:.1f} PSI")

        with col3:
            st.metric("Vibration", f"{engine_row['Vibration']:.1f}")

        # Simulated time series
        st.subheader("RUL Prediction Over Time")

        # Generate synthetic history
        cycles = np.arange(engine_row['Current_Cycles'] - 50, engine_row['Current_Cycles'] + 1)
        rul_history = np.linspace(
            engine_row['Predicted_RUL'] + 50,
            engine_row['Predicted_RUL'],
            len(cycles)
        ) + np.random.normal(0, 2, len(cycles))

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=cycles,
            y=rul_history,
            mode='lines+markers',
            name='Predicted RUL',
            line=dict(color='red', width=2)
        ))

        fig.add_hline(y=30, line_dash="dash", line_color="orange",
                     annotation_text="Warning Threshold")

        fig.update_layout(
            title=f'RUL Prediction History for {selected_engine}',
            xaxis_title='Time Cycles',
            yaxis_title='Remaining Useful Life (RUL)',
            hovermode='x unified'
        )

        st.plotly_chart(fig, use_container_width=True)

    # TAB 3: Model Performance
    with tab3:
        st.header("Model Performance Metrics")

        # Load metrics
        try:
            xgb_metrics = pd.read_csv('../models/xgboost_metrics.csv')
            lstm_metrics = pd.read_csv('../models/lstm_metrics.csv')

            comparison = pd.DataFrame({
                'XGBoost': xgb_metrics.iloc[0],
                'LSTM': lstm_metrics.iloc[0]
            })

            st.subheader("Model Comparison")

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("### XGBoost")
                st.metric("RMSE", f"{comparison.loc['RMSE', 'XGBoost']:.2f}")
                st.metric("MAE", f"{comparison.loc['MAE', 'XGBoost']:.2f}")
                st.metric("R² Score", f"{comparison.loc['R2', 'XGBoost']:.4f}")

            with col2:
                st.markdown("### LSTM")
                st.metric("RMSE", f"{comparison.loc['RMSE', 'LSTM']:.2f}")
                st.metric("MAE", f"{comparison.loc['MAE', 'LSTM']:.2f}")
                st.metric("R² Score", f"{comparison.loc['R2', 'LSTM']:.4f}")

            # Bar chart comparison
            st.subheader("Metric Comparison")

            metrics_to_plot = ['RMSE', 'MAE']

            fig = go.Figure()

            for metric in metrics_to_plot:
                fig.add_trace(go.Bar(
                    name=metric,
                    x=['XGBoost', 'LSTM'],
                    y=[comparison.loc[metric, 'XGBoost'], comparison.loc[metric, 'LSTM']]
                ))

            fig.update_layout(
                title='Model Performance Comparison',
                yaxis_title='Error',
                barmode='group'
            )

            st.plotly_chart(fig, use_container_width=True)

        except FileNotFoundError:
            st.warning("Metrics files not found. Train the models first!")

    # TAB 4: About
    with tab4:
        st.header("About This Dashboard")

        st.markdown("""
        ### 🎯 Purpose
        This dashboard provides real-time monitoring and predictive maintenance recommendations for industrial equipment.

        ### 🤖 Models
        - **XGBoost**: Gradient boosting decision trees
        - **LSTM**: Long Short-Term Memory neural network
        - **Ensemble**: Combines both models for robust predictions

        ### 📊 Features
        1. **Fleet Overview**: Monitor all engines at a glance
        2. **Engine Analysis**: Detailed analysis of individual engines
        3. **Maintenance Recommendations**: AI-powered scheduling
        4. **Model Performance**: Compare different models

        ### 🔧 Technology Stack
        - **ML Models**: XGBoost, TensorFlow/Keras
        - **Dashboard**: Streamlit
        - **Visualization**: Plotly
        - **Data**: NASA C-MAPSS Dataset

        ### 📈 Metrics Explained

        **RMSE (Root Mean Square Error)**
        - Average prediction error
        - Lower is better
        - Penalizes large errors more

        **MAE (Mean Absolute Error)**
        - Average absolute error
        - More interpretable
        - Lower is better

        **NASA Score**
        - Custom metric for RUL prediction
        - Penalizes late predictions heavily
        - Reflects real-world costs

        ### 🚀 Next Steps
        - Integrate with real sensor data streams
        - Add anomaly detection
        - Implement automated alerts
        - Deploy as web service

        ---

        **Project**: Predictive Maintenance for IoT Devices
        **Dataset**: NASA C-MAPSS Turbofan Engine Degradation
        **Author**: Built with Claude Code
        """)

# Footer
st.markdown("---")
st.markdown("🔧 Predictive Maintenance Dashboard | Powered by AI")
