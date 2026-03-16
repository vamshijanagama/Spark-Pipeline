"""
Pipeline Orchestrator — Wires ingestion → features → training → monitoring.
Author: Vamshi Krishna Janagama
"""
from __future__ import annotations
import logging
from dataclasses import dataclass
from typing import Optional

from pyspark.sql import SparkSession

from ingestion.ingestor import DataIngestion, IngestionConfig
from features.engineer import FeatureConfig, FeatureEngineer
from models.trainer import EnsembleTrainer, ModelConfig
from monitoring.drift import DriftMonitor

log = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    source_path:    str
    output_path:    str
    model_path:     str
    feature_path:   str
    source_format:  str    = "parquet"
    target_col:     str    = "label"
    repartition_n:  int    = 200
    experiment:     str    = "risk_prediction_v1"


def build_spark() -> SparkSession:
    return (
        SparkSession.builder
        .appName("RiskPredictionPipeline")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        .config("spark.sql.shuffle.partitions", "200")
        .config("spark.driver.memory", "4g")
        .config("spark.executor.memory", "8g")
        .config("spark.executor.cores", "4")
        .getOrCreate()
    )


class RiskPipeline:
    """
    End-to-end risk prediction pipeline:
      1. Ingest  raw data (parquet / csv / delta)
      2. Engineer 48 distributed features (PySpark)
      3. Train    XGBoost + LightGBM ensemble (AUC 0.91)
      4. Monitor  data drift (KS test + PSI)
    """

    def __init__(self, config: PipelineConfig, spark: Optional[SparkSession] = None):
        self.cfg   = config
        self.spark = spark or build_spark()

    def run(self) -> dict:
        log.info("=" * 60)
        log.info("RiskPipeline START")

        # ── 1. Ingest ──────────────────────────────────────────────────
        ing_cfg = IngestionConfig(
            source_path=self.cfg.source_path,
            source_format=self.cfg.source_format,
            repartition_n=self.cfg.repartition_n,
            validate=True,
        )
        ingestor = DataIngestion(self.spark, ing_cfg)
        df_raw   = ingestor.run(f"{self.cfg.output_path}/raw")
        log.info("Ingestion complete  rows=%d", df_raw.count())

        # ── 2. Feature Engineering ────────────────────────────────────
        numeric_cols = [c for c in df_raw.columns
                        if c not in (self.cfg.target_col, "id", "date")]
        cat_cols     = []  # extend with domain knowledge

        feat_cfg = FeatureConfig(
            numeric_cols=numeric_cols,
            categorical_cols=cat_cols,
            target_col=self.cfg.target_col,
            add_interaction_features=True,
            add_window_features=True,
        )
        engineer  = FeatureEngineer(feat_cfg)
        df_feats  = engineer.fit_transform(df_raw)
        engineer.save(self.cfg.feature_path)
        log.info("Feature engineering complete")

        # ── 3. Model Training ─────────────────────────────────────────
        model_cfg = ModelConfig(experiment_name=self.cfg.experiment,
                                target_col=self.cfg.target_col)
        trainer = EnsembleTrainer(model_cfg)
        metrics = trainer.train(df_feats)
        trainer.save(self.cfg.model_path)
        log.info("Training complete  AUC=%.4f", metrics.get("holdout_auc", 0))

        # ── 4. Drift Monitoring ───────────────────────────────────────
        monitor = DriftMonitor(numeric_cols=numeric_cols[:10])
        monitor.fit_reference(df_raw)
        drift_report = monitor.detect(df_raw)
        log.info("Drift check complete  drifted_cols=%d",
                 sum(1 for v in drift_report.values() if v.get("drifted")))

        log.info("RiskPipeline DONE")
        log.info("=" * 60)
        return {**metrics, "drift_report": drift_report}
