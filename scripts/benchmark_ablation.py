"""Automated Engineering Ablation Study for PrecisionPulse PdM.

Quantifies two core ML systems design decisions with leakage-free GroupKFold CV:
  1. Time-Domain Only vs. Full DSP (Time + Welch PSD Frequency Bands)
  2. Naive 0.50 Cutoff vs. Cost-Aware Thresholding (Unplanned Downtime vs Preventive Swap INR)

Usage:
    python scripts/benchmark_ablation.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from precisionpulse.config import ARTIFACTS_DIR  # noqa: E402
from precisionpulse.data.simulator import build_demo_bosch_dataset, build_demo_vmc_dataset  # noqa: E402
from precisionpulse.models.cost_threshold import optimize_cost_threshold  # noqa: E402


def run_ablation() -> dict:
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.metrics import average_precision_score, mean_squared_error
    from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

    # 1. VMC Milling Flank Wear: Time-only vs Time + Welch PSD Frequency
    vmc = build_demo_vmc_dataset(n_cases=16, runs_per_case=12, seed=42)
    freq_tokens = ("spec_centroid", "spec_entropy", "dom_freq", "low_band", "mid_band", "high_band")
    time_cols = [c for c in vmc.X.columns if not any(tok in c for tok in freq_tokens)]
    full_cols = list(vmc.X.columns)

    gkf = GroupKFold(n_splits=5)
    vmc_results = {}
    for label, cols in [("time_domain_only", time_cols), ("full_dsp_time_plus_psd", full_cols)]:
        oof = np.zeros_like(vmc.y)
        est = RandomForestRegressor(n_estimators=180, min_samples_leaf=2, random_state=42, n_jobs=-1)
        for tr, va in gkf.split(vmc.X[cols], vmc.y, vmc.groups):
            est.fit(vmc.X[cols].iloc[tr], vmc.y[tr])
            oof[va] = est.predict(vmc.X[cols].iloc[va])
        vmc_results[label] = {
            "n_features": len(cols),
            "cv_rmse_mm": round(float(np.sqrt(mean_squared_error(vmc.y, oof))), 4),
        }

    # 2. Bosch 4-Axis CNC: Time-only vs Full DSP + Cost-Aware Threshold Savings
    cnc = build_demo_bosch_dataset(n_passes=240, seed=42)
    cnc_time_cols = [c for c in cnc.X.columns if not any(tok in c for tok in freq_tokens)]
    cnc_full_cols = list(cnc.X.columns)

    sgkf = StratifiedGroupKFold(n_splits=5)
    cnc_results = {}
    best_oof = None
    for label, cols in [("time_domain_only", cnc_time_cols), ("full_dsp_time_plus_psd", cnc_full_cols)]:
        oof_prob = np.zeros(len(cnc.y), dtype=np.float64)
        est = RandomForestClassifier(
            n_estimators=180, class_weight="balanced_subsample", min_samples_leaf=3, random_state=42, n_jobs=-1
        )
        for tr, va in sgkf.split(cnc.X[cols], cnc.y, cnc.groups):
            est.fit(cnc.X[cols].iloc[tr], cnc.y[tr])
            oof_prob[va] = est.predict_proba(cnc.X[cols].iloc[va])[:, 1]
        cnc_results[label] = {
            "n_features": len(cols),
            "cv_pr_auc": round(float(average_precision_score(cnc.y, oof_prob)), 4),
        }
        if label == "full_dsp_time_plus_psd":
            best_oof = oof_prob

    assert best_oof is not None
    cost_opt = optimize_cost_threshold(
        cnc.y, best_oof, cost_false_negative=65000.0, cost_false_positive=4500.0
    )

    report = {
        "vmc_feature_ablation": vmc_results,
        "cnc_feature_ablation": cnc_results,
        "cost_threshold_ablation_inr": cost_opt.__dict__,
    }
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = ARTIFACTS_DIR / "ablation_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Ablation study saved to {out_path}")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run_ablation()
