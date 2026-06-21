# Forecastify 📈

Forecastify is a Machine Learning course project focused on hierarchical sales forecasting using the M5 Forecasting Accuracy dataset (Walmart retail data). The goal is to build, compare, and analyze various forecasting and regression models to predict unit sales accurately.

---

## 🚀 Project Overview

The project leverages a variety of traditional, machine learning, and deep learning algorithms to forecast daily product sales. The models are evaluated on key metrics including **RMSE, MAE, R², MAPE, and Forecast Accuracy (1 - WAPE)**.

### Models Implemented
1. **Baseline**: Simple historical averages/naive forecasts.
2. **Random Forest**: Ensembled decision tree regressor.
3. **XGBoost**: Extreme Gradient Boosting for tabular regression.
4. **LightGBM**: Highly efficient Gradient Boosting framework.
5. **Prophet**: Additive regression model for time-series forecasting developed by Meta.
6. **Temporal Fusion Transformer (TFT)**: Attention-based deep learning architecture for multi-horizon time series forecasting.

---

## 📁 Directory Structure

```text
Forecastify/
├── data/
│   ├── m5-forecasting-accuracy/  # Raw competition datasets
│   └── processed/                # Preprocessed CSVs (processed_data.csv)
├── docs/                         # Project documentation and PDFs
├── models/                       # Model scripts
│   ├── baseline.py
│   ├── random_forest.py
│   ├── XGBoost.py
│   ├── LightGBM.py
│   ├── Prophet.py
│   └── TFT.py
├── notebooks/                    # Jupyter notebooks / exploratory code
├── results/
│   ├── metrics/                  # CSV logs of model performance metrics
│   └── plots/                    # Generated visual comparisons (model_comparison_plot.png)
├── compare_models.py             # Script to aggregate, output, and plot comparison metrics
├── run_all.py                    # Master script to execute all models sequentially
├── utils.py                      # Data loader and metric helpers
└── .gitignore                    # Git exclusions file
```

---

## 🛠️ Getting Started

### 1. Installation
Ensure you have Python 3.8+ installed. Install the required dependencies:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn xgboost lightgbm prophet pytorch-forecasting
```

### 2. Prepare Data
Ensure your processed data file is located at:
`data/processed/processed_data.csv`

### 3. Run the Entire Pipeline
You can run all models sequentially followed by the comparison generator using the master script:
```bash
python3 run_all.py
```

### 4. Run Individual Models
If you want to train and evaluate a specific model:
```bash
python3 models/LightGBM.py
```

---

## 📊 Metrics Evaluated

The models are compared against the following metrics (implemented in `utils.py`):
*   **RMSE** (Root Mean Squared Error)
*   **MAE** (Mean Absolute Error)
*   **R²** (Coefficient of Determination)
*   **MAPE** (Mean Absolute Percentage Error)
*   **Accuracy** ($1 - \text{WAPE}$ score)
