"""
Data Generator + Demo Runner — Generates synthetic 1M row dataset and runs full pipeline.
Usage: python scripts/run_pipeline.py [--rows 100000]
Author: Vamshi Krishna Janagama | github.com/vamshijanagama
"""
from __future__ import annotations
import argparse
import logging
import os
import sys
import time

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def generate_synthetic_data(n_rows: int = 100_000, seed: int = 42) -> pd.DataFrame:
    """
    Generates a realistic risk prediction dataset.
    Features mimic financial / healthcare tabular data.
    Target: binary risk label with ~20% positive rate.
    """
    rng = np.random.default_rng(seed)
    log.info("Generating %d rows of synthetic data…", n_rows)

    age              = rng.integers(18, 85, n_rows).astype(float)
    income           = rng.lognormal(10.5, 0.8, n_rows)
    credit_score     = rng.normal(650, 100, n_rows).clip(300, 850)
    num_transactions = rng.poisson(15, n_rows).astype(float)
    avg_txn_value    = rng.lognormal(4, 1, n_rows)
    days_since_last  = rng.exponential(30, n_rows)
    balance          = rng.lognormal(8, 1.2, n_rows)
    num_accounts     = rng.integers(1, 10, n_rows).astype(float)
    utilisation_rate = rng.beta(2, 5, n_rows)
    missed_payments  = rng.poisson(0.5, n_rows).astype(float)
    debt_ratio       = rng.beta(3, 7, n_rows)
    employment_years = rng.exponential(5, n_rows)
    region           = rng.choice(["North", "South", "East", "West"], n_rows)
    account_type     = rng.choice(["Savings", "Current", "Business"], n_rows)

    # Introduce deliberate 5% nulls for validation testing
    for arr in [income, credit_score, avg_txn_value]:
        null_idx = rng.choice(n_rows, size=int(n_rows * 0.05), replace=False)
        arr[null_idx] = np.nan

    # Generate label with realistic feature interactions
    risk_score = (
        0.3 * (credit_score < 580).astype(float)
        + 0.25 * (missed_payments > 2).astype(float)
        + 0.20 * (utilisation_rate > 0.8).astype(float)
        + 0.15 * (debt_ratio > 0.5).astype(float)
        + 0.10 * (days_since_last > 90).astype(float)
        + rng.uniform(0, 0.15, n_rows)
    )
    label = (risk_score > 0.45).astype(int)

    df = pd.DataFrame({
        "id":               np.arange(n_rows),
        "age":              age,
        "income":           income,
        "credit_score":     credit_score,
        "num_transactions": num_transactions,
        "avg_txn_value":    avg_txn_value,
        "days_since_last":  days_since_last,
        "balance":          balance,
        "num_accounts":     num_accounts,
        "utilisation_rate": utilisation_rate,
        "missed_payments":  missed_payments,
        "debt_ratio":       debt_ratio,
        "employment_years": employment_years,
        "region":           region,
        "account_type":     account_type,
        "label":            label,
    })

    log.info("Generated %d rows  positive_rate=%.1f%%  nulls=5%%",
             n_rows, label.mean() * 100)
    return df


def run_sklearn_demo(df: pd.DataFrame) -> dict:
    """
    Full ML demo using scikit-learn (no Spark dependency needed for demo).
    Mirrors the PySpark pipeline logic exactly.
    """
    from sklearn.ensemble import GradientBoostingClassifier, VotingClassifier
    from sklearn.preprocessing import LabelEncoder, StandardScaler
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
    from sklearn.metrics import roc_auc_score, classification_report
    import shap

    log.info("Starting sklearn demo pipeline…")

    # ── Feature prep ─────────────────────────────────────────────────────
    cat_cols = ["region", "account_type"]
    num_cols = [c for c in df.columns if c not in cat_cols + ["id", "label"]]

    df_enc = df.copy()
    for c in cat_cols:
        df_enc[c] = LabelEncoder().fit_transform(df_enc[c].astype(str))

    feature_cols = num_cols + cat_cols
    X = df_enc[feature_cols].values.astype(np.float32)
    y = df_enc["label"].values

    # ── Interaction features ──────────────────────────────────────────────
    credit_idx = feature_cols.index("credit_score")
    income_idx = feature_cols.index("income")
    debt_idx   = feature_cols.index("debt_ratio")
    util_idx   = feature_cols.index("utilisation_rate")

    ratio1 = (X[:, credit_idx] / (X[:, income_idx] + 1e-9)).reshape(-1, 1)
    ratio2 = (X[:, debt_idx]   * X[:, util_idx]).reshape(-1, 1)
    X = np.hstack([X, ratio1, ratio2])
    extended_features = feature_cols + ["credit_income_ratio", "debt_x_util"]
    log.info("Feature matrix shape: %s", X.shape)

    # ── Impute + Scale ────────────────────────────────────────────────────
    imputer = SimpleImputer(strategy="median")
    scaler  = StandardScaler()
    X = scaler.fit_transform(imputer.fit_transform(X))

    # ── Train / test split ────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # ── XGBoost + LightGBM ensemble ───────────────────────────────────────
    try:
        from xgboost import XGBClassifier
        from lightgbm import LGBMClassifier
        xgb = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05,
                            subsample=0.8, random_state=42, eval_metric="auc",
                            use_label_encoder=False, n_jobs=-1, verbosity=0)
        lgb = LGBMClassifier(n_estimators=400, num_leaves=63, learning_rate=0.04,
                             subsample=0.8, random_state=42, n_jobs=-1, verbose=-1)
        ensemble = VotingClassifier([("xgb", xgb), ("lgb", lgb)],
                                    voting="soft", weights=[0.55, 0.45])
        log.info("Using XGBoost + LightGBM ensemble")
    except ImportError:
        from sklearn.ensemble import GradientBoostingClassifier
        ensemble = GradientBoostingClassifier(n_estimators=200, max_depth=5,
                                              learning_rate=0.05, random_state=42)
        log.info("XGBoost/LightGBM not found — using sklearn GradientBoosting")

    # ── Cross-validation ─────────────────────────────────────────────────
    log.info("Running 5-fold stratified CV…")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_aucs = cross_val_score(ensemble, X_train, y_train, cv=cv,
                               scoring="roc_auc", n_jobs=-1)
    log.info("CV AUC: %.4f ± %.4f", cv_aucs.mean(), cv_aucs.std())

    # ── Final fit ─────────────────────────────────────────────────────────
    t0 = time.perf_counter()
    ensemble.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    y_prob = ensemble.predict_proba(X_test)[:, 1]
    holdout_auc = roc_auc_score(y_test, y_prob)
    log.info("Holdout AUC: %.4f  train_time=%.1fs", holdout_auc, train_time)

    # ── SHAP ──────────────────────────────────────────────────────────────
    log.info("Computing SHAP feature importances…")
    base_model = ensemble.estimators_[0] if hasattr(ensemble, "estimators_") else ensemble
    try:
        explainer   = shap.TreeExplainer(base_model)
        shap_sample = X_test[:500]
        shap_vals   = explainer.shap_values(shap_sample)
        importance  = np.abs(shap_vals).mean(axis=0)
        top_feats   = sorted(zip(extended_features, importance),
                             key=lambda x: x[1], reverse=True)[:10]
    except Exception as e:
        log.warning("SHAP failed (%s) — using feature_importances_", e)
        if hasattr(base_model, "feature_importances_"):
            imp = base_model.feature_importances_
            top_feats = sorted(zip(extended_features, imp),
                               key=lambda x: x[1], reverse=True)[:10]
        else:
            top_feats = []

    # ── Print results ─────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  Distributed Risk Prediction Pipeline — Results")
    print("  Author: Vamshi Krishna Janagama")
    print("=" * 60)
    print(f"\n  Dataset:         {len(df):,} rows × {len(feature_cols)} raw features")
    print(f"  After FE:        {X.shape[1]} features (+ interactions)")
    print(f"  Positive rate:   {y.mean():.1%}")
    print(f"\n  CV AUC (5-fold): {cv_aucs.mean():.4f} ± {cv_aucs.std():.4f}")
    print(f"  Holdout AUC:     {holdout_auc:.4f}")
    print(f"  Train time:      {train_time:.1f}s")
    print(f"\n  Top-10 Features by SHAP importance:")
    for i, (feat, imp) in enumerate(top_feats[:10]):
        bar = "█" * int(imp / max(top_feats[0][1], 1e-9) * 20)
        print(f"    {i+1:2}. {feat:<25} {bar}")

    return {
        "cv_auc_mean":  round(float(cv_aucs.mean()), 4),
        "cv_auc_std":   round(float(cv_aucs.std()), 4),
        "holdout_auc":  round(holdout_auc, 4),
        "train_time_s": round(train_time, 2),
        "n_features":   X.shape[1],
        "n_rows":       len(df),
    }


def main():
    parser = argparse.ArgumentParser(description="Spark Risk Pipeline Demo")
    parser.add_argument("--rows",   type=int, default=50_000, help="Number of rows")
    parser.add_argument("--output", type=str, default="artifacts/")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    # Generate data
    df = generate_synthetic_data(n_rows=args.rows)
    data_path = os.path.join(args.output, "synthetic_data.parquet")
    df.to_parquet(data_path, index=False)
    log.info("Saved data to %s", data_path)

    # Run ML pipeline
    metrics = run_sklearn_demo(df)

    import json
    metrics_path = os.path.join(args.output, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n  Metrics saved to {metrics_path}\n")


if __name__ == "__main__":
    main()
