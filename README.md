Time Series Demand Forecasting Engine

What Is This Project?

Retail businesses lose revenue every day because of poor demand forecasting — they either **overstock** (wasted inventory) or **understock** (lost sales).

This project builds a **multi-model forecasting engine** that:
- Analyzes **3 million+ historical sales records** across 54 stores
- Detects **trends, seasonality, and patterns** in the data
- Trains **3 different forecasting models** and compares their accuracy
- Presents everything in a **live interactive dashboard**

> "Forecasting is not about predicting the future — it's about reducing uncertainty."


Dataset

| Property | Details |
|---|---|
| **Source** | Kaggle — Store Sales Time Series Forecasting |
| **Records** | 3,000,888 rows |
| **Stores** | 54 retail stores |
| **Product Families** | 33 categories (Beverages, Beauty, Electronics...) |
| **Time Period** | Jan 2013 – Aug 2017 (4.5 years) |
| **Features** | Date, Store, Product Family, Sales, Promotions |

---

Project Structure

```
time-series-forecasting/
│
├── 📁 data/
│   └── processed/              # Cleaned & split datasets
│       ├── daily_sales_clean.csv
│       ├── train_data.csv
│       ├── test_data.csv
│       └── *.png               # EDA visualizations
│
├── 📓 notebooks/
│   ├── 01_EDA.ipynb            # Exploratory Data Analysis
│   ├── 02_preprocessing.ipynb  # Data cleaning & splitting
│   └── 03_modelling.ipynb      # Model training & evaluation
│
├── 📄 app.py                   # Streamlit dashboard
├── 📄 requirements.txt
└── 📄 README.md
```

---

How It Works — Step by Step

```
Raw Data (3M records)
        │
        ▼
   EDA & Analysis
   (Trend, Seasonality, ADF Test)
        │
        ▼
   Preprocessing
   (Aggregate → Clean → Train/Test Split)
        │
        ▼
   3 Models Trained
   ┌──────────────────────────────┐
   │ SARIMA  │ Holt-Winters │ XGBoost │
   └──────────────────────────────┘
        │
        ▼
   Evaluation & Comparison
   (MAE, RMSE, MAPE)
        │
        ▼
   Streamlit Dashboard
```



Models Explained

 1. SARIMA — Seasonal AutoRegressive Integrated Moving Average
> Classical statistical model. Best for capturing **linear trends and seasonality**.
- Parameters: (p=1, d=1, q=1) × (P=1, D=1, Q=1, s=7)
- Handles weekly seasonality automatically
- Strong baseline model

 2. Holt-Winters Exponential Smoothing
> Smoothing-based model. Best for **short-term forecasting with trend + season**.
- Uses additive trend + additive seasonality
- Seasonal period = 7 (weekly pattern)
- More adaptive than SARIMA

 3. XGBoost — Extreme Gradient Boosting 
> Machine learning model. Best for **capturing complex non-linear patterns**.
- Feature engineered with lag variables (7, 14, 30 days)
- Rolling averages as features
- Calendar features: day of week, month, quarter

**Feature Engineering for XGBoost:**
```python
lag_7       → Sales from 7 days ago
lag_14      → Sales from 14 days ago
lag_30      → Sales from 30 days ago
rolling_7   → 7-day rolling average
rolling_30  → 30-day rolling average
dayofweek   → Monday=0 ... Sunday=6
month       → 1–12
quarter     → 1–4
```

---

 Results

| Model | MAE | RMSE | MAPE | Rank |
|---|---|---|---|---|
| XGBoost ||  1st |
| Holt-Winters| | 2nd |
| **SARIMA** | | 3rd |

> Fill in your actual numbers from `03_modelling.ipynb` Cell 6 output

**Metric Definitions:**
- **MAE** (Mean Absolute Error) — Average prediction error in units
- **RMSE** (Root Mean Squared Error) — Penalizes large errors more
- **MAPE** (Mean Absolute % Error) — Error as a percentage *(lower = better)*

---

 Key Findings from EDA

- *Upward trend** — Sales grew consistently from 2013 to 2017
- *Weekly seasonality** — Sales peak on weekends, dip on Mondays
- *Holiday spikes** — Clear sales surge at year-end
- *Zero null values** — Dataset was remarkably clean
- *Non-stationary** — ADF test p-value = 0.089 (handled by models internally)

---

## Run This Project Locally

### Prerequisites
- Python 3.10+
- Git

### Setup
```bash
# 1. Clone the repo
git clone https://github.com/DevExplorer-85/time_series_forecasting.git
cd time_series_forecasting

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add dataset
# Download train.csv from Kaggle:
# https://www.kaggle.com/competitions/store-sales-time-series-forecasting
# Place it in: data/raw/train.csv

# 5. Run notebooks in order
# notebooks/01_EDA.ipynb
# notebooks/02_preprocessing.ipynb
# notebooks/03_modelling.ipynb

# 6. Launch dashboard
streamlit run app.py
```

---

##  Tech Stack

| Category | Tools |

| **Language** | Python 3.13 |
| **Data** | Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn, Plotly |
| **Statistical Models** | Statsmodels (SARIMA, Holt-Winters) |
| **ML Model** | XGBoost |
| **Dashboard** | Streamlit |
| **Environment** | Jupyter Notebooks, VS Code |

---

## Notebooks Overview

| Notebook | What It Does |
|---|---|
| `01_EDA.ipynb` | Load data, visualize trends, seasonal decomposition, stationarity test |
| `02_preprocessing.ipynb` | Handle missing dates, train/test split (80/20 chronological) |
| `03_modelling.ipynb` | Train SARIMA, Holt-Winters, XGBoost — evaluate and compare |

