"""Concurrent latency & throughput load-test harness for PrecisionPulse PdM.

Supports both:
  - In-process DSP + inference latency benchmarking (`--target local`, no server needed)
  - Live HTTP concurrent load testing against FastAPI (`--target http://localhost:8000`)

Usage:
    python scripts/load_test.py --target local --requests 120 --workers 4
    python scripts/load_test.py --target http://localhost:8000 --requests 120 --workers 8
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from precisionpulse.data.simulator import simulate_bosch_cnc_waveforms  # noqa: E402
from precisionpulse.models.inference import PrecisionPulseInference  # noqa: E402


def run_load_test(target: str = "local", total_requests: int = 100, workers: int = 4) -> dict:
    waves = simulate_bosch_cnc_waveforms(anomalous=True, operation_id=4, n_samples=512)
    payload = {
        "machine_id": "CNC-BOSCH-M01",
        "operation_id": 4,
        "sampling_rate_hz": 2000.0,
        "channels": {k: v.tolist() for k, v in waves.items()},
    }

    if target == "local":
        engine = PrecisionPulseInference()

        def call_once(_idx: int) -> tuple[bool, float]:
            t0 = time.perf_counter()
            res = engine.predict_cnc_anomaly(waves, operation_id=4, fs=2000.0)
            return ("anomaly_probability" in res, (time.perf_counter() - t0) * 1000.0)
    else:
        import requests

        url = f"{target.rstrip('/')}/v1/ingest/edge"

        def call_once(_idx: int) -> tuple[bool, float]:
            t0 = time.perf_counter()
            try:
                r = requests.post(url, json=payload, timeout=10)
                return (r.status_code == 200, (time.perf_counter() - t0) * 1000.0)
            except Exception:
                return (False, (time.perf_counter() - t0) * 1000.0)

    latencies: list[float] = []
    errors = 0
    t_wall_0 = time.perf_counter()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(call_once, i) for i in range(total_requests)]
        for fut in as_completed(futs):
            ok, ms = fut.result()
            latencies.append(ms)
            if not ok:
                errors += 1

    wall_s = max(time.perf_counter() - t_wall_0, 1e-6)
    summary = {
        "target": target,
        "total_requests": total_requests,
        "workers": workers,
        "errors": errors,
        "error_rate_pct": round((errors / max(total_requests, 1)) * 100.0, 2),
        "throughput_req_per_sec": round(total_requests / wall_s, 2),
        "latency_ms": {
            "p50": round(float(np.percentile(latencies, 50)), 2),
            "p95": round(float(np.percentile(latencies, 95)), 2),
            "p99": round(float(np.percentile(latencies, 99)), 2),
            "max": round(float(np.max(latencies)), 2),
        },
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="PrecisionPulse concurrent load-test harness")
    parser.add_argument("--target", default="local", help="'local' or FastAPI base URL e.g. http://localhost:8000")
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    summary = run_load_test(args.target, args.requests, args.workers)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
