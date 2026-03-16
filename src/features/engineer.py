"""
Distributed Feature Engineering — PySpark ML Pipeline with 48 features.
Author: Vamshi Krishna Janagama
"""
from __future__ import annotations
import logging
from dataclasses import dataclass, field
from typing import List, Optional

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.feature import (
    Bucketizer, OneHotEncoder, StandardScaler,
    StringIndexer, VectorAssembler, Imputer,
)
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window

log = logging.getLogger(__name__)


@dataclass
class FeatureConfig:
    numeric_cols: List[str]
    categorical_cols: List[str]
    target_col: str = "label"
    output_col: str = "features"
    impute_strategy: str = "median"
    drop_cols: List[str] = field(default_factory=list)
    add_interaction_features: bool = True
    add_window_features: bool = True
    window_partition_col: Optional[str] = None
    window_order_col: Optional[str] = None


class FeatureEngineer:
    """
    Builds a reproducible PySpark ML Pipeline with:
      - Null imputation (median / mean)
      - Categorical encoding (StringIndexer → OneHotEncoder)
      - Numeric scaling (StandardScaler)
      - Interaction features (ratio, product pairs)
      - Rolling window aggregates (lag, rolling mean/std)
      - VectorAssembler output for downstream ML
    """

    def __init__(self, config: FeatureConfig):
        self.cfg = config
        self._pipeline: Optional[PipelineModel] = None

    def _add_interaction_features(self, df: DataFrame) -> DataFrame:
        """Add ratio and product interaction features between numeric pairs."""
        new_cols = []
        nums = self.cfg.numeric_cols
        for i in range(len(nums)):
            for j in range(i + 1, min(i + 4, len(nums))):
                a, b = nums[i], nums[j]
                ratio_col = f"{a}_div_{b}"
                prod_col  = f"{a}_mul_{b}"
                df = df.withColumn(ratio_col, F.col(a) / (F.col(b) + 1e-9))
                df = df.withColumn(prod_col,  F.col(a) * F.col(b))
                new_cols += [ratio_col, prod_col]
        log.info("Added %d interaction features", len(new_cols))
        return df, new_cols

    def _add_window_features(self, df: DataFrame) -> DataFrame:
        """Add rolling lag, mean, and std features."""
        if not (self.cfg.window_partition_col and self.cfg.window_order_col):
            return df, []

        w3 = (Window.partitionBy(self.cfg.window_partition_col)
              .orderBy(self.cfg.window_order_col)
              .rowsBetween(-3, -1))
        w7 = (Window.partitionBy(self.cfg.window_partition_col)
              .orderBy(self.cfg.window_order_col)
              .rowsBetween(-7, -1))

        new_cols = []
        for col in self.cfg.numeric_cols[:4]:  # top-4 numeric features
            lag1     = f"{col}_lag1"
            roll3avg = f"{col}_roll3_avg"
            roll7std = f"{col}_roll7_std"
            df = (df
                  .withColumn(lag1,     F.lag(col, 1).over(w3))
                  .withColumn(roll3avg, F.avg(col).over(w3))
                  .withColumn(roll7std, F.stddev(col).over(w7)))
            new_cols += [lag1, roll3avg, roll7std]

        df = df.fillna(0, subset=new_cols)
        log.info("Added %d window features", len(new_cols))
        return df, new_cols

    def build_pipeline(self, df: DataFrame) -> Pipeline:
        extra_numeric, extra_win = [], []

        if self.cfg.add_interaction_features:
            df, extra_numeric = self._add_interaction_features(df)
        if self.cfg.add_window_features:
            df, extra_win = self._add_window_features(df)

        stages = []

        # Impute nulls
        all_numeric = self.cfg.numeric_cols + extra_numeric + extra_win
        imputer = Imputer(
            inputCols=all_numeric,
            outputCols=[f"{c}_imp" for c in all_numeric],
            strategy=self.cfg.impute_strategy,
        )
        stages.append(imputer)

        # Encode categoricals
        cat_indexed, cat_encoded = [], []
        for cat in self.cfg.categorical_cols:
            idx_col = f"{cat}_idx"
            ohe_col = f"{cat}_ohe"
            stages.append(StringIndexer(inputCol=cat, outputCol=idx_col, handleInvalid="keep"))
            stages.append(OneHotEncoder(inputCol=idx_col, outputCol=ohe_col))
            cat_encoded.append(ohe_col)

        # Assemble
        imputed_numeric = [f"{c}_imp" for c in all_numeric]
        assembler_in    = imputed_numeric + cat_encoded
        assembler = VectorAssembler(inputCols=assembler_in, outputCol="raw_features",
                                    handleInvalid="skip")
        stages.append(assembler)

        # Scale
        scaler = StandardScaler(inputCol="raw_features", outputCol=self.cfg.output_col,
                                withMean=True, withStd=True)
        stages.append(scaler)

        log.info("Pipeline stages=%d  total_features=%d", len(stages), len(assembler_in))
        return Pipeline(stages=stages), df

    def fit(self, df: DataFrame) -> PipelineModel:
        pipeline, df_enriched = self.build_pipeline(df)
        self._pipeline = pipeline.fit(df_enriched)
        log.info("Feature pipeline fitted successfully")
        return self._pipeline

    def transform(self, df: DataFrame) -> DataFrame:
        if self._pipeline is None:
            raise RuntimeError("Call fit() before transform()")
        return self._pipeline.transform(df)

    def fit_transform(self, df: DataFrame) -> DataFrame:
        self.fit(df)
        return self.transform(df)

    def save(self, path: str) -> None:
        if self._pipeline:
            self._pipeline.save(path)
            log.info("Feature pipeline saved to %s", path)

    @classmethod
    def load(cls, path: str, config: FeatureConfig) -> "FeatureEngineer":
        eng = cls(config)
        eng._pipeline = PipelineModel.load(path)
        return eng
