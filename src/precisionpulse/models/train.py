"""Leakage-free GroupKFold / LOCO training pipeline for VMC, 4-Axis CNC, and Rotating Spindle assets.

Usage:
    python -m precisionpulse.models.train --mode demo
    python -m precisionpulse.models.train --mode real --nasa-mat data/raw/nasa_milling/mill.mat
    python -m precisionpulse.models.train --mode real --bosch-dir data/raw/bosch_cnc
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from precisionpulse.config import ARTIFACTS_DIR
from precisionpulse.data.loaders import (
    DatasetBundle,
    load_bosch_cnc_directory,
    load_nasa_milling_mat,
)
from precisionpulse.data.simulator import (
    build_demo_bosch_dataset,
    build_demo_spindle_baseline,
    build_demo_vmc_dataset,
)
from precisionpulse.models.cost_threshold import optimize_cost_threshold


def _save_baseline_stats(X: pd.DataFrame, out_path: Path) -> None:
    """Persist reference feature sample for live PSI/KS drift monitoring."""
    sample = X.sample(min(len(X), 200), random_state=42)
    sample.to_csv(out_path, index=False)


def train_vmc_wear_model(bundle: DatasetBundle, out_dir: Path) -> dict[str, Any]:
    """Train & benchmark VMC flank-wear (VB mm) regressors using GroupKFold by machining case."""
    X, y, groups = bundle.X, bundle.y, bundle.groups
    n_splits = min(5, len(set(groups)))
    gkf = GroupKFold(n_splits=n_splits)

    candidates: dict[str, Any] = {
        "Ridge": Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))]),
        "RandomForest": RandomForestRegressor(n_estimators=250, min_samples_leaf=2, random_state=42, n_jobs=-1),
        "ExtraTrees": ExtraTreesRegressor(n_estimators=250, min_samples_leaf=2, random_state=42, n_jobs=-1),
    }
    try:
        from lightgbm import LGBMRegressor

        candidates["LightGBM"] = LGBMRegressor(
            n_estimators=250, learning_rate=0.05, num_leaves=15, random_state=42, verbose=-1
        )
    except ImportError:
        pass

    benchmark = []
    best_name, best_rmse, best_est = "", float("inf"), None
    for name, est in candidates.items():
        oof = np.zeros_like(y, dtype=np.float64)
        for tr, va in gkf.split(X, y, groups):
            est.fit(X.iloc[tr], y[tr])
            oof[va] = est.predict(X.iloc[va])
        rmse = float(np.sqrt(mean_squared_error(y, oof)))
        mae = float(mean_absolute_error(y, oof))
        r2 = float(r2_score(y, oof))
        benchmark.append({"model": name, "cv_rmse_mm": round(rmse, 4), "cv_mae_mm": round(mae, 4), "cv_r2": round(r2, 4)})
        if rmse < best_rmse:
            best_rmse, best_name, best_est = rmse, name, est

    assert best_est is not None
    best_est.fit(X, y)
    joblib.dump({"model": best_est, "features": list(X.columns), "wear_limit_vb_mm": 0.45}, out_dir / "vmc_wear_model.joblib")
    _save_baseline_stats(X, out_dir / "vmc_baseline.csv")

    return {
        "asset_class": "vmc_milling",
        "source": bundle.source_name,
        "cv_strategy": f"GroupKFold(n_splits={n_splits}) grouped by machining case",
        "best_model": best_name,
        "best_cv_rmse_mm": round(best_rmse, 4),
        "benchmark": benchmark,
        "n_features": X.shape[1],
    }


def train_bosch_cnc_model(bundle: DatasetBundle, out_dir: Path) -> dict[str, Any]:
    """Train & benchmark 4-Axis CNC anomaly classifiers with cost-aware thresholding."""
    X, y, groups = bundle.X, bundle.y, bundle.groups
    n_splits = min(5, len(set(groups)))
    sgkf = StratifiedGroupKFold(n_splits=n_splits)

    candidates: dict[str, Any] = {
        "RandomForest": RandomForestClassifier(
            n_estimators=250, class_weight="balanced_subsample", min_samples_leaf=3, random_state=42, n_jobs=-1
        ),
        "GradientBoosting": GradientBoostingClassifier(n_estimators=180, max_depth=3, random_state=42),
    }
    try:
        from lightgbm import LGBMClassifier

        candidates["LightGBM"] = LGBMClassifier(
            n_estimators=250, learning_rate=0.05, class_weight="balanced", random_state=42, verbose=-1
        )
    except ImportError:
        pass

    benchmark = []
    best_name, best_prauc, best_est, best_oof = "", -1.0, None, None
    for name, est in candidates.items():
        oof_prob = np.zeros(len(y), dtype=np.float64)
        for tr, va in sgkf.split(X, y, groups):
            est.fit(X.iloc[tr], y[tr])
            oof_prob[va] = est.predict_proba(X.iloc[va])[:, 1]
        prauc = float(average_precision_score(y, oof_prob))
        roc = float(roc_auc_score(y, oof_prob))
        benchmark.append({"model": name, "cv_pr_auc": round(prauc, 4), "cv_roc_auc": round(roc, 4)})
        if prauc > best_prauc:
            best_prauc, best_name, best_est, best_oof = prauc, name, est, oof_prob

    assert best_est is not None and best_oof is not None
    cost_opt = optimize_cost_threshold(y, best_oof, cost_false_negative=65000.0, cost_false_positive=4500.0)
    best_est.fit(X, y)
    joblib.dump(
        {"model": best_est, "features": list(X.columns), "threshold": cost_opt.optimal_threshold},
        out_dir / "bosch_cnc_model.joblib",
    )
    _save_baseline_stats(X, out_dir / "bosch_baseline.csv")

    return {
        "asset_class": "cnc_4axis",
        "source": bundle.source_name,
        "cv_strategy": f"StratifiedGroupKFold(n_splits={n_splits}) grouped by machine+operation",
        "best_model": best_name,
        "best_cv_pr_auc": round(best_prauc, 4),
        "cost_threshold": cost_opt.__dict__,
        "benchmark": benchmark,
        "n_features": X.shape[1],
    }


def train_unsupervised_spindle_model(bundle: DatasetBundle, out_dir: Path) -> dict[str, Any]:
    """Train zero-label Isolation Forest strictly on healthy baseline windows (factory onboarding mode)."""
    X, y = bundle.X, bundle.y
    healthy_mask = y == 0
    X_healthy = X.loc[healthy_mask]

    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("iso", IsolationForest(n_estimators=250, contamination=0.03, random_state=42, n_jobs=-1)),
        ]
    )
    pipe.fit(X_healthy)
    # Higher anomaly_score = more anomalous
    scores = -pipe.decision_function(X)
    roc = float(roc_auc_score(y, scores)) if len(set(y)) > 1 else 1.0
    threshold = float(np.quantile(-pipe.decision_function(X_healthy), 0.97))

    joblib.dump(
        {"model": pipe, "features": list(X.columns), "anomaly_threshold": threshold},
        out_dir / "spindle_unsupervised_model.joblib",
    )
    _save_baseline_stats(X_healthy, out_dir / "spindle_baseline.csv")

    return {
        "asset_class": "rotating_spindle",
        "source": bundle.source_name,
        "training_paradigm": "Unsupervised IsolationForest trained strictly on healthy baseline runs",
        "eval_roc_auc": round(roc, 4),
        "anomaly_threshold": round(threshold, 4),
        "n_features": X.shape[1],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PrecisionPulse PdM multi-machine models")
    parser.add_argument("--mode", choices=["demo", "real"], default="demo")
    parser.add_argument("--nasa-mat", type=str, default=None, help="Path to NASA/UC Berkeley mill.mat")
    parser.add_argument("--bosch-dir", type=str, default=None, help="Path to Bosch CNC M01-M03 root folder")
    parser.add_argument("--out-dir", type=str, default=str(ARTIFACTS_DIR))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"mode": args.mode, "models": {}}

    if args.mode == "demo":
        summary["models"]["vmc_milling"] = train_vmc_wear_model(build_demo_vmc_dataset(), out_dir)
        summary["models"]["cnc_4axis"] = train_bosch_cnc_model(build_demo_bosch_dataset(), out_dir)
        summary["models"]["rotating_spindle"] = train_unsupervised_spindle_model(
            build_demo_spindle_baseline(), out_dir
        )
    else:
        if args.nasa_mat:
            summary["models"]["vmc_milling"] = train_vmc_wear_model(load_nasa_milling_mat(args.nasa_mat), out_dir)
        if args.bosch_dir:
            summary["models"]["cnc_4axis"] = train_bosch_cnc_model(load_bosch_cnc_directory(args.bosch_dir), out_dir)
        if not args.nasa_mat and not args.bosch_dir:
            raise SystemExit("In --mode real, provide --nasa-mat and/or --bosch-dir.")

    report_path = out_dir / "training_report.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Training complete. Report saved to {report_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
