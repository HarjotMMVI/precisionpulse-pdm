"""Unit tests for cost-aware decision threshold optimization."""
from __future__ import annotations

import unittest

import numpy as np

from precisionpulse.models.cost_threshold import optimize_cost_threshold


class TestCostThreshold(unittest.TestCase):
    def test_high_downtime_cost_lowers_threshold(self) -> None:
        y_true = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
        y_prob = np.array([0.05, 0.10, 0.15, 0.22, 0.35, 0.30, 0.42, 0.60, 0.80, 0.90])
        res = optimize_cost_threshold(
            y_true=y_true,
            y_prob=y_prob,
            cost_false_negative=65000.0,
            cost_false_positive=4500.0,
        )
        self.assertLess(res.optimal_threshold, 0.5)
        self.assertLessEqual(res.expected_cost_at_optimal, res.expected_cost_at_default_0_5)
        self.assertGreater(res.savings_vs_default, 0.0)


if __name__ == "__main__":
    unittest.main()
