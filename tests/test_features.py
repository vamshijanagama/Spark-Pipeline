import numpy as np
import pandas as pd
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from monitoring.drift import DriftMonitor

class MockDF:
    def __init__(self, data):
        self._data = data
    def select(self, *cols):
        return self
    def toPandas(self):
        return pd.DataFrame(self._data)

class TestDriftMonitor:
    def test_no_drift(self):
        rng = np.random.default_rng(42)
        ref = rng.normal(0, 1, 1000)
        monitor = DriftMonitor(numeric_cols=["a"])
        monitor._reference = {"a": ref}
        same = {"a": rng.normal(0, 1, 1000).tolist()}
        report = monitor.detect(MockDF(same))
        assert not report["a"]["drifted"]

    def test_drift_detected(self):
        rng = np.random.default_rng(1)
        ref = rng.normal(0, 1, 1000)
        monitor = DriftMonitor(numeric_cols=["x"])
        monitor._reference = {"x": ref}
        shifted = {"x": rng.normal(10, 1, 1000).tolist()}
        report = monitor.detect(MockDF(shifted))
        assert report["x"]["drifted"]

    def test_psi_same_dist(self):
        monitor = DriftMonitor(numeric_cols=[])
        ref  = np.random.normal(0, 1, 1000)
        same = np.random.normal(0.1, 1, 1000)
        assert monitor._psi(ref, same) < 0.2

    def test_psi_different_dist(self):
        monitor = DriftMonitor(numeric_cols=[])
        ref  = np.random.normal(0, 1, 1000)
        diff = np.random.normal(8, 1, 1000)
        assert monitor._psi(ref, diff) > 0.2
