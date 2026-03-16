"""
Distributed ETL Ingestion — PySpark-based data ingestion with validation.
Author: Vamshi Krishna Janagama
"""
from __future__ import annotations
import logging
from dataclasses import dataclass
from typing import Dict, List, Optional

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StructType

log = logging.getLogger(__name__)


@dataclass
class IngestionConfig:
    source_path: str
    source_format: str = "parquet"       # parquet | csv | json | delta
    partition_cols: List[str] = None
    repartition_n: int = 200
    validate: bool = True
    null_threshold: float = 0.05         # fail if any col has > 5% nulls
    duplicate_key_cols: List[str] = None


class DataIngestion:
    """
    Production-grade distributed ingestion with:
      - Multi-format source support
      - Schema enforcement
      - Null / duplicate validation
      - Partitioned writes
    """

    def __init__(self, spark: SparkSession, config: IngestionConfig):
        self.spark = spark
        self.cfg = config

    def read(self, schema: Optional[StructType] = None) -> DataFrame:
        reader = self.spark.read.format(self.cfg.source_format)
        if schema:
            reader = reader.schema(schema)
        if self.cfg.source_format == "csv":
            reader = reader.option("header", "true").option("inferSchema", "true")
        df = reader.load(self.cfg.source_path)
        log.info("Loaded %d rows from %s", df.count(), self.cfg.source_path)
        return df.repartition(self.cfg.repartition_n)

    def validate(self, df: DataFrame) -> Dict[str, object]:
        report: Dict[str, object] = {"passed": True, "issues": []}
        n = df.count()

        # null check
        for col_name in df.columns:
            null_frac = df.filter(F.col(col_name).isNull()).count() / max(n, 1)
            if null_frac > self.cfg.null_threshold:
                msg = f"{col_name}: {null_frac:.1%} nulls exceeds threshold {self.cfg.null_threshold:.1%}"
                report["issues"].append(msg)
                report["passed"] = False
                log.warning("Validation: %s", msg)

        # duplicate check
        if self.cfg.duplicate_key_cols:
            dupes = (
                df.groupBy(self.cfg.duplicate_key_cols)
                .count()
                .filter(F.col("count") > 1)
                .count()
            )
            if dupes > 0:
                msg = f"{dupes} duplicate keys found on {self.cfg.duplicate_key_cols}"
                report["issues"].append(msg)
                report["passed"] = False
                log.warning("Validation: %s", msg)

        report["row_count"] = n
        report["column_count"] = len(df.columns)
        log.info("Validation %s — %d issues", "PASSED" if report["passed"] else "FAILED",
                 len(report["issues"]))
        return report

    def write(self, df: DataFrame, output_path: str, mode: str = "overwrite") -> None:
        writer = df.write.mode(mode).format("parquet")
        if self.cfg.partition_cols:
            writer = writer.partitionBy(*self.cfg.partition_cols)
        writer.save(output_path)
        log.info("Written %s → %s  mode=%s", df.__class__.__name__, output_path, mode)

    def run(self, output_path: str, schema: Optional[StructType] = None) -> DataFrame:
        df = self.read(schema)
        if self.cfg.validate:
            report = self.validate(df)
            if not report["passed"]:
                raise ValueError(f"Ingestion validation failed: {report['issues']}")
        self.write(df, output_path)
        return df
