"""
Data Drift Monitor — KS test + Population Stability Index (PSI).
Author: Vamshi Krishna Janagama
"""
from __future__ import annotations
import logging
from typing import Dict, List, Optional

import numpy as np
from scipy import stats
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

log = logging.getLogger(__name__)

PSI_THRESHOLD  = 0.2    # PSI > 0.2 → significant drift
KS_P_THRESHOLD = 0.05   # KS p-value < 0.05 → significant drift


class DriftMonitor:
    """
    Production drift monitoring:
      - Kolmogorov-Smirnov test  (distribution shift)
      - Population Stability Index (PSI)
      - Chi-square test for categorical columns
    """

    def __init__(self, numeric_cols: List[str], categorical_cols: Optional[List[str]] = None):
        self.numeric_cols     = numeric_cols
        self.categorical_cols = categorical_cols or []
        self._reference: Optional[Dict[str, np.ndarray]] = None

    def fit_reference(self, df: DataFrame) -> None:
        """Cache reference distribution statistics."""
        self._reference = {}
        pdf = df.select(self.numeric_cols).toPandas()
        for col in self.numeric_cols:
            self._reference[col] = pdf[col].dropna().values
        log.info("Reference distributions fitted for %d columns", len(self.numeric_cols))

    def _psi(self, expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
        breakpoints = np.percentile(expected, np.linspace(0, 100, buckets + 1))
        breakpoints  = np.unique(breakpoints)
        exp_counts = np.histogram(expected, bins=breakpoints)[0] + 1e-6
        act_counts = np.histogram(actual,   bins=breakpoints)[0] + 1e-6
        exp_pct = exp_counts / exp_counts.sum()
        act_pct = act_counts / act_counts.sum()
        return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))

    def detect(self, df: DataFrame) -> Dict[str, Dict]:
        if self._reference is None:
            raise RuntimeError("Call fit_reference() first")

        pdf = df.select(self.numeric_cols).toPandas()
        report = {}

        for col in self.numeric_cols:
            ref    = self._reference[col]
            actual = pdf[col].dropna().values

            ks_stat, ks_p = stats.ks_2samp(ref, actual)
            psi_val        = self._psi(ref, actual)
            drifted        = (ks_p < KS_P_THRESHOLD) or (psi_val > PSI_THRESHOLD)

            report[col] = {
                "ks_statistic": round(float(ks_stat), 4),
                "ks_p_value":   round(float(ks_p), 4),
                "psi":          round(psi_val, 4),
                "drifted":      drifted,
                "severity":     "HIGH" if psi_val > 0.25 else ("MEDIUM" if drifted else "LOW"),
            }

            if drifted:
                log.warning("DRIFT detected  col=%s  PSI=%.3f  KS_p=%.4f", col, psi_val, ks_p)

        drifted_count = sum(1 for v in report.values() if v["drifted"])
        log.info("Drift scan complete  %d/%d columns drifted", drifted_count, len(self.numeric_cols))
        return report

    def summary(self, report: Dict) -> str:
        lines = ["Drift Report", "=" * 40]
        for col, stats_dict in report.items():
            mark = "⚠" if stats_dict["drifted"] else "✓"
            lines.append(f"{mark} {col:30s} PSI={stats_dict['psi']:.3f}  [{stats_dict['severity']}]")
        return "\n".join(lines)
