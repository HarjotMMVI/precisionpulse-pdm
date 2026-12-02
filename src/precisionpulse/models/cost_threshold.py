"""Cost-sensitive decision threshold optimizer for industrial maintenance economics."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CostOptimizationResult:
    optimal_threshold: float
    expected_cost_at_optimal: float
    expected_cost_at_default_0_5: float
    savings_vs_default: float
    precision: float
    recall: float
    false_positives: int
    false_negatives: int


def optimize_cost_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cost_false_negative: float = 65000.0,
    cost_false_positive: float = 4500.0,
    grid_size: int = 199,
) -> CostOptimizationResult:
    """Find probability threshold minimizing total shop-floor maintenance + downtime cost.

    Cost(tau) = FN * cost_unplanned_downtime + FP * cost_preventive_inspection
    """
    y_true = np.asarray(y_true, dtype=np.int64).ravel()
    y_prob = np.asarray(y_prob, dtype=np.float64).ravel()
    thresholds = np.linspace(0.05, 0.95, grid_size)

    def eval_at(tau: float) -> tuple[float, int, int, int]:
        preds = (y_prob >= tau).astype(np.int64)
        tp = int(np.sum((preds == 1) & (y_true == 1)))
        fp = int(np.sum((preds == 1) & (y_true == 0)))
        fn = int(np.sum((preds == 0) & (y_true == 1)))
        total_cost = fn * cost_false_negative + fp * cost_false_positive
        return float(total_cost), tp, fp, fn

    best_tau = 0.5
    best_cost, best_tp, best_fp, best_fn = eval_at(0.5)
    default_cost = best_cost

    for tau in thresholds:
        cost, tp, fp, fn = eval_at(float(tau))
        if cost < best_cost:
            best_cost, best_tau, best_tp, best_fp, best_fn = cost, float(tau), tp, fp, fn

    precision = best_tp / max(best_tp + best_fp, 1)
    recall = best_tp / max(best_tp + best_fn, 1)
    return CostOptimizationResult(
        optimal_threshold=round(best_tau, 4),
        expected_cost_at_optimal=round(best_cost, 2),
        expected_cost_at_default_0_5=round(default_cost, 2),
        savings_vs_default=round(default_cost - best_cost, 2),
        precision=round(precision, 4),
        recall=round(recall, 4),
        false_positives=best_fp,
        false_negatives=best_fn,
    )
