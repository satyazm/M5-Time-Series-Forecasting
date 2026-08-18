# Project: CoherentForecast-Lite
Hierarchical probabilistic demand forecasting on M5 dataset.
Stack: pandas, lightgbm, neuralforecast, hierarchicalforecast, mlflow, optuna, shap, fastapi, streamlit.

Rules:
- No look-ahead leakage: all lag/rolling features must use .shift(1) before windowing.
- Use rolling-origin CV, never random k-fold, for anything time-series.
- Prefer library implementations (hierarchicalforecast, neuralforecast) over hand-rolled math.
- Every module in src/ needs a matching test in tests/.
- Keep functions small and document assumptions inline.