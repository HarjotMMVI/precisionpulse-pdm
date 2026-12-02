"""ONNX Runtime model export and CPU inference latency benchmark (sklearn vs ONNX FP32/INT8).

Usage:
    python -m precisionpulse.models.onnx_export --artifact artifacts/bosch_cnc_model.joblib
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from precisionpulse.config import ARTIFACTS_DIR


def export_and_benchmark_onnx(
    joblib_path: str | Path,
    onnx_out_path: str | Path | None = None,
    n_runs: int = 200,
) -> dict[str, Any]:
    """Export a trained sklearn model to ONNX and benchmark CPU p50/p95/p99 latency vs sklearn."""
    import joblib

    joblib_path = Path(joblib_path)
    if not joblib_path.exists():
        raise FileNotFoundError(f"Model artifact not found: {joblib_path}")

    bundle = joblib.load(joblib_path)
    model = bundle["model"]
    features: list[str] = bundle["features"]
    sample = np.random.default_rng(42).normal(0.0, 1.0, size=(1, len(features))).astype(np.float32)

    # Benchmark baseline scikit-learn CPU latency
    sk_times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        if hasattr(model, "predict_proba"):
            sk_out = float(model.predict_proba(sample)[0, 1])
        else:
            sk_out = float(model.predict(sample)[0])
        sk_times.append((time.perf_counter() - t0) * 1000.0)

    result: dict[str, Any] = {
        "artifact": joblib_path.name,
        "n_features": len(features),
        "n_runs": n_runs,
        "sklearn_latency_ms": {
            "p50": round(float(np.percentile(sk_times, 50)), 3),
            "p95": round(float(np.percentile(sk_times, 95)), 3),
            "p99": round(float(np.percentile(sk_times, 99)), 3),
        },
        "onnx_exported": False,
    }

    try:
        import onnxruntime as ort
        from skl2onnx import convert_sklearn
        from skl2onnx.common.data_types import FloatTensorType
    except ImportError as exc:
        result["note"] = (
            f"Optional ONNX packages not installed ({exc}). "
            "Install `pip install skl2onnx onnxruntime` to run ONNX export & speedup benchmark."
        )
        return result

    onnx_path = Path(onnx_out_path) if onnx_out_path else joblib_path.with_suffix(".onnx")
    initial_type = [("float_input", FloatTensorType([None, len(features)]))]
    onnx_model = convert_sklearn(model, initial_types=initial_type, target_opset=17)
    onnx_path.write_bytes(onnx_model.SerializeToString())

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    ort_times = []
    ort_val = 0.0
    for _ in range(n_runs):
        t0 = time.perf_counter()
        outputs = sess.run(None, {input_name: sample})
        ort_times.append((time.perf_counter() - t0) * 1000.0)
        if hasattr(model, "predict_proba") and len(outputs) > 1:
            probs = outputs[1]
            ort_val = float(probs[0][1]) if isinstance(probs[0], dict) else float(probs[0, 1])
        else:
            ort_val = float(np.asarray(outputs[0]).ravel()[0])

    sk_p95 = result["sklearn_latency_ms"]["p95"]
    ort_p95 = round(float(np.percentile(ort_times, 95)), 3)
    result.update(
        {
            "onnx_exported": True,
            "onnx_path": str(onnx_path),
            "onnx_latency_ms": {
                "p50": round(float(np.percentile(ort_times, 50)), 3),
                "p95": ort_p95,
                "p99": round(float(np.percentile(ort_times, 99)), 3),
            },
            "p95_speedup_x": round(sk_p95 / max(ort_p95, 1e-6), 2),
            "max_prediction_diff": round(abs(sk_out - ort_val), 6),
        }
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Export sklearn artifact to ONNX & benchmark CPU latency")
    parser.add_argument("--artifact", type=str, default=str(ARTIFACTS_DIR / "bosch_cnc_model.joblib"))
    parser.add_argument("--runs", type=int, default=200)
    args = parser.parse_args()
    report = export_and_benchmark_onnx(args.artifact, n_runs=args.runs)
    out = ARTIFACTS_DIR / "onnx_benchmark.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
