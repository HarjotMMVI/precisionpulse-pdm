"""Sensor data-drift monitoring using Population Stability Index (PSI) and KS two-sample test."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


@dataclass
class FeatureDriftReport:
    feature: str
    psi: float
    ks_stat: float
    ks_pvalue: float
    status: str  # "OK", "WARNING", "DRIFT"


def compute_psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index between reference baseline and live feature window."""
    ref = np.asarray(reference, dtype=np.float64)
    cur = np.asarray(current, dtype=np.float64)
    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if edges.size < 3:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    ref_pct = np.clip(ref_counts / max(ref.size, 1), 1e-4, None)
    cur_pct = np.clip(cur_counts / max(cur.size, 1), 1e-4, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def evaluate_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    features: list[str] | None = None,
    psi_warn: float = 0.10,
    psi_alert: float = 0.25,
) -> dict[str, Any]:
    """Evaluate drift across numeric features and return a structured monitoring report."""
    cols = features or [c for c in reference_df.columns if c in current_df.columns]
    reports: list[dict[str, Any]] = []
    n_drift = 0
    n_warn = 0

    for col in cols:
        ref = reference_df[col].dropna().to_numpy(dtype=np.float64)
        cur = current_df[col].dropna().to_numpy(dtype=np.float64)
        if ref.size < 5 or cur.size < 5:
            continue
        psi = compute_psi(ref, cur)
        ks_res = ks_2samp(ref, cur)
        if psi >= psi_alert or ks_res.pvalue < 0.001:
            status = "DRIFT"
            n_drift += 1
        elif psi >= psi_warn or ks_res.pvalue < 0.05:
            status = "WARNING"
            n_warn += 1
        else:
            status = "OK"

        reports.append(
            {
                "feature": col,
                "psi": round(psi, 4),
                "ks_stat": round(float(ks_res.statistic), 4),
                "ks_pvalue": round(float(ks_res.pvalue), 6),
                "status": status,
            }
        )

    reports.sort(key=lambda r: r["psi"], reverse=True)
    overall = "DRIFT" if n_drift > 0 else ("WARNING" if n_warn > 0 else "OK")
    return {
        "overall_status": overall,
        "features_checked": len(reports),
        "drifted_count": n_drift,
        "warning_count": n_warn,
        "top_features": reports[:15],
    }
