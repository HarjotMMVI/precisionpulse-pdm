"""Unit tests for PSI and Kolmogorov-Smirnov sensor drift detection."""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from precisionpulse.monitoring.drift import compute_psi, evaluate_drift


class TestDriftMonitor(unittest.TestCase):
    def test_no_drift_on_same_distribution(self) -> None:
        rng = np.random.default_rng(42)
        ref = pd.DataFrame({"rms": rng.normal(1.0, 0.2, 600), "kurt": rng.normal(0.0, 0.5, 600)})
        cur = pd.DataFrame({"rms": rng.normal(1.0, 0.2, 400), "kurt": rng.normal(0.0, 0.5, 400)})
        report = evaluate_drift(ref, cur)
        self.assertEqual(report["overall_status"], "OK")
        self.assertEqual(report["drifted_count"], 0)

    def test_detects_severe_drift(self) -> None:
        rng = np.random.default_rng(1)
        ref = pd.DataFrame({"rms": rng.normal(1.0, 0.2, 300)})
        cur = pd.DataFrame({"rms": rng.normal(2.5, 0.2, 150)})
        psi = compute_psi(ref["rms"].to_numpy(), cur["rms"].to_numpy())
        self.assertGreater(psi, 0.25)
        report = evaluate_drift(ref, cur)
        self.assertEqual(report["overall_status"], "DRIFT")
        self.assertEqual(report["drifted_count"], 1)


if __name__ == "__main__":
    unittest.main()
