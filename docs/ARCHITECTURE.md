# System Architecture, Trade-offs & Failure-Modes Playbook

This document captures the ML systems design decisions, engineering trade-offs, and failure modes of **PrecisionPulse PdM v2.0**—written for technical design reviews and interviews.

## 1. End-to-End Architecture

```text
[Physical ESP32 + MPU6050]  or  [NASA / Bosch / CWRU Real Datasets]
            │                                    │
            ▼ (HTTP POST / MQTT)                 ▼ (Batch Loader)
    [Edge Ingestion Gateway]            [Leakage-Free GroupKFold Trainer]
            │                                    │
            ├──► [Unified DSP Engine (Time + Welch PSD)] ◄── Online/Offline Parity Verified
            │                                    │
            ▼                                    ▼
[1m / 15m Sliding-Window Store]        [Model Registry + ONNX Export]
            │                                    │
            └──────────────► [FastAPI REST + WebSocket Server]
                                     │              │
                                     ▼              ▼
                         [SQLite Audit Store]  [PSI/KS Drift Monitor]
                                     │
                                     ▼
                         [Streamlit Industrial Command Center]
```

## 2. Key Engineering Trade-offs

| Decision | Chosen Approach | Alternative Rejected | Why |
| :--- | :--- | :--- | :--- |
| **Cross-validation split** | `GroupKFold` / `StratifiedGroupKFold` by machining case or machine+operation | Random `train_test_split` | Sequential cuts from the same carbide tool are strongly autocorrelated; random splitting leaks tool state and inflates R² / PR-AUC artificially. |
| **Feature extraction** | Deterministic 14-feature DSP vector per channel (Time + Welch PSD) | Raw 1D-CNN end-to-end | Real industrial datasets have only 16–50 distinct tool-wear trajectories; physics-grounded DSP features + GBDT/RF generalize better under low sample regimes and run in <10 ms on CPU. |
| **Alert thresholding** | Cost-aware optimization (`FN * downtime_cost + FP * swap_cost`) | Fixed `0.50` probability cutoff | Missing a catastrophic CNC spindle/tool failure costs ~14x more than a preventive carbide insert inspection. |
| **Cold-start factory onboarding** | Unsupervised `IsolationForest` trained strictly on healthy baseline runs | Supervised transfer from public dataset | Every real CNC/spindle has different mount stiffness and harmonics; zero-label onboarding lets a workshop deploy in week 1 without historical failure labels. |
| **Model serving** | FastAPI + optional ONNX Runtime CPU export | Heavy GPU microservice | Shop-floor edge boxes (industrial PCs / Raspberry Pi / mini-PCs) rarely have GPUs; ONNX Runtime delivers deterministic low-latency CPU inference. |

## 3. What Breaks at 10x Load & How to Scale
1. **SQLite write contention:** At >100 concurrent machines streaming at 1 Hz, replace `src/precisionpulse/storage/db.py` with PostgreSQL + TimescaleDB for time-series partitioning.
2. **In-memory sliding window:** `SlidingWindowFeatureStore` currently lives in API process memory. In a multi-worker deployment (`uvicorn --workers 4`), back it with **Redis Streams / Sorted Sets** so all workers share rolling 1m/15m state.
3. **Sensor calibration drift:** Re-mounting an accelerometer slightly changes its resonant peak. The PSI/KS drift endpoint (`/v1/drift`) flags distribution shifts (`PSI >= 0.25`) so engineers trigger baseline re-calibration rather than trusting silent bad predictions.
