# CoherentForecast-Lite

Hierarchical probabilistic demand forecasting on the M5 dataset using advanced machine learning and deep learning techniques.

## Overview

CoherentForecast-Lite is a comprehensive forecasting pipeline that predicts product demand across multiple hierarchical levels (store, category, department). It combines statistical modeling, LightGBM gradient boosting, and neural network approaches to deliver accurate, calibrated probabilistic forecasts.

## Key Features

- **Hierarchical Forecasting**: Maintains coherence across multiple aggregation levels
- **Probabilistic Predictions**: Generates prediction intervals across multiple quantiles (0.005, 0.025, 0.165, 0.25, 0.5, 0.75, 0.835, 0.975, 0.995)
- **Multiple Modeling Approaches**: Baseline methods, LightGBM, and neural networks
- **Experiment Tracking**: MLflow integration for model versioning and parameter management
- **Hyperparameter Optimization**: Optuna-based tuning for LightGBM models
- **Feature Importance Analysis**: SHAP-based interpretability
- **Robust Validation**: Rolling-origin cross-validation to prevent look-ahead bias

## Tech Stack

- **Data Processing**: pandas, numpy
- **Traditional ML**: LightGBM
- **Neural Networks**: NeuralForecast, PyTorch
- **Hierarchical Methods**: HierarchicalForecast
- **Experiment Tracking**: MLflow
- **Hyperparameter Tuning**: Optuna
- **Interpretability**: SHAP
- **API & UI**: FastAPI, Streamlit
- **Testing**: pytest

## Project Structure

```
.
├── data/                    # Data directory
│   ├── raw/                 # Original M5 dataset files
│   │   ├── calendar.csv
│   │   ├── sales_train_evaluation.csv
│   │   ├── sales_train_validation.csv
│   │   ├── sample_submission.csv
│   │   └── sell_prices.csv
│   └── processed/           # Preprocessed features and targets
├── src/                     # Core modules
│   ├── preprocess.py        # Data cleaning and feature engineering
│   ├── features.py          # Feature creation and validation
│   ├── cv.py                # Cross-validation strategies
│   ├── train_baselines.py   # Baseline forecasting models
│   ├── train_lightgbm.py    # LightGBM pipeline
│   ├── metrics.py           # Evaluation metrics (WRMSSE, quantile loss)
│   └── __init__.py
├── tests/                   # Test suite (mirrors src/)
│   ├── test_preprocess.py
│   ├── test_features.py
│   ├── test_cv.py
│   ├── test_train_baselines.py
│   ├── test_train_lightgbm.py
│   ├── test_metrics.py
│   └── __init__.py
├── notebooks/               # Jupyter notebooks
│   └── 01_eda.ipynb        # Exploratory data analysis
├── mlruns/                  # MLflow experiment tracking
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd TSF
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify installation**
   ```bash
   pytest tests/
   ```

## Data

The M5 dataset includes:
- **sales_train_validation.csv**: Historical daily sales (1,000 time steps)
- **sales_train_evaluation.csv**: Extended historical sales (1,913 time steps)
- **calendar.csv**: Date information and holidays
- **sell_prices.csv**: Historical pricing data

Data hierarchy:
- Level 0: Aggregated across all items
- Levels 1-2: By state and store
- Levels 3-4: By category and department
- Level 5: Individual SKU (bottom level)

## Usage

### 1. Data Preparation
```bash
python src/preprocess.py
```

### 2. Feature Engineering
```bash
python src/features.py
```

### 3. Train Baseline Models
```bash
python src/train_baselines.py
```

### 4. Train LightGBM Models
```bash
python src/train_lightgbm.py
```

### 5. View Experiment Results
```bash
mlflow ui  # Open http://localhost:5000
```

## Key Principles

- **No Look-Ahead Leakage**: All lag and rolling features use `.shift(1)` before windowing
- **Time Series Validation**: Rolling-origin cross-validation, never random k-fold
- **Library-First**: Prefer HierarchicalForecast and NeuralForecast implementations over hand-rolled math
- **Test Coverage**: Every module in `src/` has matching tests in `tests/`
- **Code Quality**: Small, focused functions with inline assumption documentation

## Evaluation Metrics

- **WRMSSE** (Weighted Root Mean Square Scaled Error): Primary hierarchical metric
- **Pinball Loss**: Quantile-specific evaluation for probabilistic forecasts
- **Scaled RMSSE**: Alternative metric supporting hierarchical validation

## Contributing

1. Write tests for new features in `tests/`
2. Ensure all tests pass: `pytest tests/`
3. Follow the established code style and module structure
4. Document assumptions in function docstrings and inline comments

## License

[Add your license here]

## Contact

[Add contact information here]
