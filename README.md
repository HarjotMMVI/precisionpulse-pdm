# PrecisionPulse PdM

[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?style=flat-square&logo=githubactions&logoColor=white)](.github/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
---
title: PrecisionPulse PdM
sdk: docker
app_port: 7860
---
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU%20Serving-005CED?style=flat-square&logo=onnx&logoColor=white)](src/precisionpulse/models/onnx_export.py)

Industrial predictive maintenance platform for **precision-engineering machinery** — combining high-frequency DSP feature extraction, leakage-free GroupKFold benchmarks, PyTorch 1D-CNN GPU training (Colab Pro) with ONNX Runtime CPU serving, real-time sliding-window telemetry, and an ESP32 + MPU6050 edge ingestion pipeline.

## Architecture

```mermaid
flowchart LR
    A[ESP32 + MPU6050 / Real Datasets] --> B[Unified DSP Engine\nTime + Welch PSD]
    A --> C[Colab Pro PyTorch 1D-CNN\nBoschResNet1D -> ONNX]
    B --> D[GroupKFold ML Trainer\nRidge / RF / LightGBM / IForest]
    B --> E[1m / 15m Sliding-Window\nFeature Store]
    C --> F[FastAPI Server\nREST + WebSocket + SCADA UI]
    D --> F
    E --> F
    F --> G[SQLite Audit Ledger]
    F --> H[PSI / KS Drift Monitor]
```

## Supported Industrial Assets & Datasets

| Asset | Real Machine | Benchmark Dataset | Task & Signals |
| :--- | :--- | :--- | :--- |
| **VMC-MATSUURA-01** | Matsuura MC-510V Vertical CNC | [NASA / UC Berkeley Milling Wear](https://data.nasa.gov/dataset/milling-wear) | Flank wear (`VB`, mm) & RUL regression from 6 channels (250 Hz) |
| **CNC-BOSCH-M01 / M02** | Bosch 4-Axis Horizontal CNC | [Bosch CNC Machining (UCI 752)](https://archive.ics.uci.edu/dataset/752/bosch+cnc+machining+dataset) | `good` vs `bad` process anomaly detection from 2 kHz X/Y/Z vibration |
| **SPINDLE-GRIND-01** | Precision Grinder / Motor Spindle | [CWRU Bearing Data Center](https://engineering.case.edu/bearingdatacenter) | Zero-label factory onboarding via unsupervised `IsolationForest` |
| **Edge Hardware Node** | Any workshop motor / spindle | `edge/esp32_mpu6050/esp32_mpu6050.ino` | 500 Hz tri-axial HTTP/MQTT uplink to `POST /v1/ingest/edge` |

## Measured Local Benchmarks (Python 3.12, CPU)

| Benchmark | Measured Result |
| :--- | :--- |
| **ONNX Runtime CPU Speedup (`bosch_cnc_model.onnx`)** | `35.24 ms` (sklearn p95) → **`0.025 ms`** (ONNX p95) · **~1,410x speedup**, `0.0` prediction diff |
| **Live DSP + Inference Latency** | `~13–16 ms` end-to-end (waveform → 14 DSP features/channel → model prediction) |
| **Online / Offline Feature Parity** | `0.0` max absolute difference across all extracted DSP features |
| **Automated Test Suite** | `pytest -v` — all unit, drift, DSP, streaming, SQLite, and FastAPI integration tests passing |

## Quickstart (Single Server — Bespoke SCADA Console + API)

```powershell
# 1. Create virtual environment & install
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .

# 2. Train models & generate ONNX + ablation reports
python -m precisionpulse.models.train --mode demo
python scripts/benchmark_ablation.py
python -m precisionpulse.models.onnx_export --artifact artifacts/bosch_cnc_model.joblib

# 3. Launch FastAPI + Bespoke SCADA Console (single command!)
uvicorn precisionpulse.api.main:app --host 0.0.0.0 --port 8000 --reload
```

Open **`http://localhost:8000/`** for the custom SCADA telemetry console, and **`http://localhost:8000/docs`** for Swagger API docs.

## Training PyTorch 1D-CNN on Google Colab Pro (Bosch CNC)

1. Upload `notebooks/train_bosch_1dcnn_colab.py` to Google Colab Pro (select **T4 / L4 / A100 GPU**).
2. Download the Bosch CNC Machining dataset (`M01–M03`) from [boschresearch/CNC_Machining](https://github.com/boschresearch/CNC_Machining) or [Kaggle](https://www.kaggle.com/datasets/maximilianfellhuber/cnc-machining-data/data) into `/content/bosch_cnc`.
3. Run:
   ```bash
   !pip install -q onnx onnxruntime h5py scikit-learn
   !python train_bosch_1dcnn_colab.py --bosch-dir /content/bosch_cnc --epochs 25 --out-dir /content/out
   ```
4. Copy the exported `/content/out/bosch_1dcnn.onnx` and `cnn_training_report.json` into your local `artifacts/` folder—`PrecisionPulseInference` automatically detects and serves `bosch_1dcnn.onnx` via ONNX Runtime on CPU.

## Documentation
- [Architecture, Trade-offs & 10x Scaling Plan](docs/ARCHITECTURE.md)
- [ESP32 + MPU6050 Edge Hardware Pilot Guide](edge/README.md)
- [GitHub Publishing Checklist](docs/GITHUB_RELEASE.md)
