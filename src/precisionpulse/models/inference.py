"""Unified multi-machine inference engine supporting sklearn, ONNX Runtime (1D-CNN / GBDT), and linear/tree drivers."""
from __future__ import annotations

import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from precisionpulse.config import ARTIFACTS_DIR
from precisionpulse.features.dsp import extract_multichannel_features


class PrecisionPulseInference:
    """Loads trained VMC, 4-Axis CNC (sklearn or Colab-trained PyTorch 1D-CNN ONNX), and Spindle models."""

    def __init__(self, artifacts_dir: str | Path = ARTIFACTS_DIR) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self._cache: dict[str, Any] = {}

    def _load_bundle(self, filename: str) -> dict[str, Any] | None:
        if filename in self._cache:
            return self._cache[filename]
        path = self.artifacts_dir / filename
        if not path.exists():
            return None
        import joblib

        bundle = joblib.load(path)
        self._cache[filename] = bundle
        return bundle

    def _load_onnx_session(self, filename: str) -> Any | None:
        key = f"onnx::{filename}"
        if key in self._cache:
            return self._cache[key]
        path = self.artifacts_dir / filename
        if not path.exists():
            return None
        try:
            import onnxruntime as ort

            sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            self._cache[key] = sess
            return sess
        except Exception:
            return None

    def _top_feature_contributors(self, model: Any, feature_names: list[str], x_row: pd.DataFrame) -> list[dict[str, Any]]:
        """Extract top 5 feature drivers for both tree models (feature_importances_) and linear models (coef_)."""
        est = list(model.named_steps.values())[-1] if hasattr(model, "named_steps") else model
        weights = getattr(est, "feature_importances_", None)
        if weights is None:
            coef = getattr(est, "coef_", None)
            if coef is not None:
                weights = np.abs(np.asarray(coef).ravel())
        if weights is None or len(weights) != len(feature_names):
            return []
        idx = np.argsort(weights)[::-1][:5]
        return [
            {
                "feature": feature_names[int(i)],
                "value": round(float(x_row.iloc[0, int(i)]), 4),
                "importance": round(float(weights[int(i)]), 4),
            }
            for i in idx
        ]

    def predict_vmc_wear(
        self,
        channels: Mapping[str, list[float] | np.ndarray],
        doc_mm: float = 1.5,
        feed_mm_rev: float = 0.5,
        material_code: int = 1,
        fs: float = 250.0,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        feats = extract_multichannel_features(
            {k: np.asarray(v, dtype=np.float64) for k, v in channels.items()},
            fs=fs,
            metadata={"DOC_mm": doc_mm, "feed_mm_rev": feed_mm_rev, "material_code": float(material_code)},
        )
        bundle = self._load_bundle("vmc_wear_model.joblib")
        wear_limit = 0.45

        if bundle is not None:
            cols = bundle["features"]
            x_df = pd.DataFrame([{c: feats.get(c, 0.0) for c in cols}])
            vb_mm = float(np.clip(bundle["model"].predict(x_df)[0], 0.0, 1.2))
            wear_limit = float(bundle.get("wear_limit_vb_mm", 0.45))
            drivers = self._top_feature_contributors(bundle["model"], cols, x_df)
            model_source = "trained_artifact"
        else:
            vb_mm = float(np.clip(0.18 * feats.get("vib_spindle__rms", 0.2) + 0.12 * feats.get("AE_spindle__rms", 0.1), 0.0, 1.0))
            drivers = []
            model_source = "dsp_heuristic_fallback"

        rul_pct = float(np.clip((1.0 - vb_mm / wear_limit) * 100.0, 0.0, 100.0))
        severity = "CRITICAL" if vb_mm >= wear_limit else ("WARNING" if vb_mm >= 0.78 * wear_limit else "HEALTHY")
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "predicted_flank_wear_vb_mm": round(vb_mm, 4),
            "wear_limit_vb_mm": wear_limit,
            "estimated_rul_pct": round(rul_pct, 1),
            "severity": severity,
            "model_source": model_source,
            "top_drivers": drivers,
            "latency_ms": latency_ms,
            "dsp_summary": {
                "vib_spindle_rms": round(feats.get("vib_spindle__rms", 0.0), 4),
                "vib_spindle_kurtosis": round(feats.get("vib_spindle__kurtosis", 0.0), 4),
                "ae_spindle_rms": round(feats.get("AE_spindle__rms", 0.0), 4),
                "spindle_current_rms": round(feats.get("smcAC__rms", 0.0), 4),
            },
        }

    def predict_cnc_anomaly(
        self,
        channels: Mapping[str, list[float] | np.ndarray],
        operation_id: int = 3,
        fs: float = 2000.0,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        arr_map = {k: np.asarray(v, dtype=np.float64) for k, v in channels.items()}
        feats = extract_multichannel_features(arr_map, fs=fs, metadata={"operation_id": float(operation_id)})

        # Prefer Colab-trained PyTorch 1D-CNN ONNX if dropped into artifacts/bosch_1dcnn.onnx
        cnn_sess = self._load_onnx_session("bosch_1dcnn.onnx")
        bundle = self._load_bundle("bosch_cnc_model.joblib")
        threshold = float(bundle.get("threshold", 0.45)) if bundle else 0.45

        if cnn_sess is not None and all(ax in arr_map for ax in ("acc_x", "acc_y", "acc_z")):
            win = np.stack([arr_map["acc_x"], arr_map["acc_y"], arr_map["acc_z"]], axis=0).astype(np.float32)
            win = (win - win.mean(axis=1, keepdims=True)) / (win.std(axis=1, keepdims=True) + 1e-6)
            inp_name = cnn_sess.get_inputs()[0].name
            logit = float(cnn_sess.run(None, {inp_name: win[None, :, :]})[0].ravel()[0])
            prob = float(1.0 / (1.0 + np.exp(-logit)))
            drivers = []
            model_source = "pytorch_1dcnn_onnx"
        elif bundle is not None:
            cols = bundle["features"]
            x_df = pd.DataFrame([{c: feats.get(c, 0.0) for c in cols}])
            prob = float(bundle["model"].predict_proba(x_df)[0, 1])
            drivers = self._top_feature_contributors(bundle["model"], cols, x_df)
            model_source = "trained_artifact"
        else:
            high_energy = np.mean([feats.get(f"acc_{ax}__high_band", 0.0) for ax in ("x", "y", "z")])
            prob = float(np.clip(high_energy * 1.6, 0.0, 1.0))
            drivers = []
            model_source = "dsp_heuristic_fallback"

        is_anomaly = prob >= threshold
        severity = "CRITICAL" if is_anomaly else ("WARNING" if prob >= 0.75 * threshold else "HEALTHY")
        return {
            "anomaly_probability": round(prob, 4),
            "cost_optimal_threshold": round(threshold, 4),
            "is_anomaly": is_anomaly,
            "severity": severity,
            "model_source": model_source,
            "top_drivers": drivers,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "dsp_summary": {
                "acc_z_rms": round(feats.get("acc_z__rms", 0.0), 4),
                "acc_z_kurtosis": round(feats.get("acc_z__kurtosis", 0.0), 4),
                "acc_z_high_band": round(feats.get("acc_z__high_band", 0.0), 4),
            },
        }

    def predict_spindle_unsupervised(
        self,
        channels: Mapping[str, list[float] | np.ndarray],
        fs: float = 12000.0,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        feats = extract_multichannel_features(
            {k: np.asarray(v, dtype=np.float64) for k, v in channels.items()},
            fs=fs,
        )
        bundle = self._load_bundle("spindle_unsupervised_model.joblib")
        if bundle is not None:
            cols = bundle["features"]
            x_df = pd.DataFrame([{c: feats.get(c, 0.0) for c in cols}])
            score = float(-bundle["model"].decision_function(x_df)[0])
            threshold = float(bundle.get("anomaly_threshold", 0.0))
            model_source = "trained_unsupervised_iforest"
        else:
            score = float(feats.get("drive_end_acc__kurtosis", 0.0) * 0.1 + feats.get("drive_end_acc__high_band", 0.0))
            threshold = 0.35
            model_source = "dsp_heuristic_fallback"

        is_anomaly = score >= threshold
        severity = "CRITICAL" if is_anomaly else "HEALTHY"
        return {
            "anomaly_score": round(score, 4),
            "baseline_threshold": round(threshold, 4),
            "is_anomaly": is_anomaly,
            "severity": severity,
            "model_source": model_source,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "dsp_summary": {
                "drive_end_rms": round(feats.get("drive_end_acc__rms", 0.0), 4),
                "drive_end_kurtosis": round(feats.get("drive_end_acc__kurtosis", 0.0), 4),
                "drive_end_crest": round(feats.get("drive_end_acc__crest", 0.0), 4),
            },
        }
