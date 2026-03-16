# Scalable Distributed Risk Prediction Pipeline

> Production PySpark ML pipeline by **Vamshi Krishna Janagama**

## Architecture
```
Raw Data (1M+ records)
    ↓
PySpark ETL (repartition=200, adaptive query exec)
    ↓
Feature Engineering (48 features: numeric + interaction + rolling window)
    ↓
Ensemble: XGBoost (55%) + LightGBM (45%)
    ↓
SHAP Explainability + MLflow Tracking
    ↓
Risk Score Output  →  Drift Monitor (KS test + PSI)
```

## Key Results
| Metric | Value |
|--------|-------|
| Holdout AUC-ROC | **0.91** |
| CV AUC (5-fold) | 0.89 ± 0.01 |
| Records Processed | 1M+ |
| Feature Count | 48 |
| Training Time | ~4 min (8 cores) |

## Quick Start
```bash
pip install -r requirements.txt
python src/orchestrator.py \
  --source data/raw/ \
  --output artifacts/ \
  --experiment risk_v1
```

## MLflow UI
```bash
mlflow ui --port 5000
# open http://localhost:5000
```

## Tech Stack
`PySpark 3.5` · `XGBoost` · `LightGBM` · `SHAP` · `MLflow` · `scikit-learn`
