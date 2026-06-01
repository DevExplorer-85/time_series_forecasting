import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

# ── Page Config ──────────────────────────────────────────
st.set_page_config(
    page_title="Sales Forecasting Engine",
    page_icon="📈",
    layout="wide"
)

# ── Custom CSS ───────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .metric-card {
        background: #1e2130;
        border-radius: 10px;
        padding: 15px;
        text-align: center;
    }
    h1 { color: #00d4ff; }
</style>
""", unsafe_allow_html=True)

# ── Header ───────────────────────────────────────────────
st.title("📈 Time Series Demand Forecasting Engine")
st.markdown("**Multi-model forecasting using SARIMA, Holt-Winters & XGBoost**")
st.markdown("---")

# ── Load Data ────────────────────────────────────────────
@st.cache_data
def load_data():
    train = pd.read_csv('data/processed/train_data.csv',
                        index_col=0, parse_dates=True)
    test = pd.read_csv('data/processed/test_data.csv',
                       index_col=0, parse_dates=True)
    return train, test

train, test = load_data()

# ── Sidebar ──────────────────────────────────────────────
st.sidebar.title("⚙️ Settings")
model_choice = st.sidebar.selectbox(
    "Select Model",
    ["XGBoost", "SARIMA", "Holt-Winters", "All Models"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Dataset Info")
st.sidebar.metric("Train Size", f"{len(train)} days")
st.sidebar.metric("Test Size", f"{len(test)} days")
st.sidebar.metric("Total Records", f"{len(train)+len(test)} days")

# ── Train Models ─────────────────────────────────────────
@st.cache_data
def train_models(train_data, test_data):

    # SARIMA
    sarima = SARIMAX(train_data['sales'],
                     order=(1,1,1),
                     seasonal_order=(1,1,1,7))
    sarima_fit = sarima.fit(disp=False)
    sarima_pred = sarima_fit.forecast(steps=len(test_data))
    sarima_pred.index = test_data.index

    # Holt-Winters
    hw = ExponentialSmoothing(train_data['sales'],
                              trend='add', seasonal='add',
                              seasonal_periods=7)
    hw_fit = hw.fit(optimized=True)
    hw_pred = hw_fit.forecast(steps=len(test_data))
    hw_pred.index = test_data.index

    # XGBoost
    def create_features(df):
        df = df.copy()
        df['dayofweek']  = df.index.dayofweek
        df['month']      = df.index.month
        df['year']       = df.index.year
        df['quarter']    = df.index.quarter
        df['dayofyear']  = df.index.dayofyear
        df['lag_7']      = df['sales'].shift(7)
        df['lag_14']     = df['sales'].shift(14)
        df['lag_30']     = df['sales'].shift(30)
        df['rolling_7']  = df['sales'].shift(1).rolling(7).mean()
        df['rolling_30'] = df['sales'].shift(1).rolling(30).mean()
        return df

    FEATURES = ['dayofweek','month','year','quarter','dayofyear',
                'lag_7','lag_14','lag_30','rolling_7','rolling_30']

    full = pd.concat([train_data, test_data])
    full = create_features(full).dropna()
    split = len(full[full.index <= train_data.index[-1]])

    xgb_model = xgb.XGBRegressor(n_estimators=500, learning_rate=0.05,
                                  max_depth=5, random_state=42, verbosity=0)
    xgb_model.fit(full.iloc[:split][FEATURES], full.iloc[:split]['sales'])
    xgb_pred = xgb_model.predict(full.iloc[split:][FEATURES])
    xgb_index = full.iloc[split:].index

    return sarima_pred, hw_pred, xgb_pred, xgb_index, xgb_model, FEATURES

with st.spinner("⏳ Training models... please wait"):
    sarima_pred, hw_pred, xgb_pred, xgb_index, xgb_model, FEATURES = train_models(train, test)

# ── Metrics ──────────────────────────────────────────────
def get_metrics(actual, predicted):
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    mae  = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mape = np.mean(np.abs((actual - predicted) / actual)) * 100
    return round(mae,2), round(rmse,2), round(mape,2)

sarima_metrics = get_metrics(test['sales'], sarima_pred)
hw_metrics     = get_metrics(test['sales'], hw_pred)
xgb_metrics    = get_metrics(test.loc[xgb_index, 'sales'], xgb_pred)

# ── Model Comparison Table ───────────────────────────────
st.markdown("## 🏆 Model Performance Comparison")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("### 📌 SARIMA")
    st.metric("MAE",  f"{sarima_metrics[0]:,}")
    st.metric("RMSE", f"{sarima_metrics[1]:,}")
    st.metric("MAPE", f"{sarima_metrics[2]}%")

with col2:
    st.markdown("### 📌 Holt-Winters")
    st.metric("MAE",  f"{hw_metrics[0]:,}")
    st.metric("RMSE", f"{hw_metrics[1]:,}")
    st.metric("MAPE", f"{hw_metrics[2]}%")

with col3:
    st.markdown("### 📌 XGBoost ⭐")
    st.metric("MAE",  f"{xgb_metrics[0]:,}")
    st.metric("RMSE", f"{xgb_metrics[1]:,}")
    st.metric("MAPE", f"{xgb_metrics[2]}%")

st.markdown("---")

# ── Forecast Plot ────────────────────────────────────────
st.markdown("## 📊 Forecast vs Actual")

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=train.index, y=train['sales'],
    name='Train Data', line=dict(color='#555', width=1)))

fig.add_trace(go.Scatter(
    x=test.index, y=test['sales'],
    name='Actual', line=dict(color='white', width=2)))

if model_choice in ["SARIMA", "All Models"]:
    fig.add_trace(go.Scatter(
        x=test.index, y=sarima_pred,
        name='SARIMA', line=dict(color='#ff6b6b', dash='dot')))

if model_choice in ["Holt-Winters", "All Models"]:
    fig.add_trace(go.Scatter(
        x=test.index, y=hw_pred,
        name='Holt-Winters', line=dict(color='#ffd93d', dash='dot')))

if model_choice in ["XGBoost", "All Models"]:
    fig.add_trace(go.Scatter(
        x=xgb_index, y=xgb_pred,
        name='XGBoost', line=dict(color='#00d4ff', dash='dot')))

fig.update_layout(
    template='plotly_dark',
    title='Sales Forecast — Actual vs Predicted',
    xaxis_title='Date',
    yaxis_title='Sales',
    height=500,
    legend=dict(orientation='h', y=1.1)
)
st.plotly_chart(fig, use_container_width=True)

# ── Feature Importance ───────────────────────────────────
st.markdown("## 🧠 XGBoost Feature Importance")

importance = pd.DataFrame({
    'Feature': FEATURES,
    'Importance': xgb_model.feature_importances_
}).sort_values('Importance', ascending=True)

fig2 = go.Figure(go.Bar(
    x=importance['Importance'],
    y=importance['Feature'],
    orientation='h',
    marker_color='#00d4ff'
))
fig2.update_layout(
    template='plotly_dark',
    title='Which features matter most?',
    height=400
)
st.plotly_chart(fig2, use_container_width=True)

# ── Footer ───────────────────────────────────────────────
st.markdown("---")
st.markdown("Built with ❤️ using Python | SARIMA · Holt-Winters · XGBoost")