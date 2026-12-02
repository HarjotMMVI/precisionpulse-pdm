"""FastAPI production REST + WebSocket + Edge IoT + Bespoke SCADA Frontend server."""
from __future__ import annotations

import asyncio
import json
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from precisionpulse import __version__
from precisionpulse.api.schemas import (
    CncAnomalyRequest,
    DriftCheckRequest,
    EdgeIngestRequest,
    EdgeIngestResponse,
    GenericPredictionResponse,
    HealthResponse,
    SpindleUnsupervisedRequest,
    VmcPredictRequest,
)
from precisionpulse.config import ARTIFACTS_DIR, ROOT_DIR, get_machine_spec, load_fleet_config
from precisionpulse.data.simulator import (
    simulate_bosch_cnc_waveforms,
    simulate_spindle_bearing_waveforms,
    simulate_vmc_cut_waveforms,
)
from precisionpulse.features.dsp import compute_fft_spectrum
from precisionpulse.models.inference import PrecisionPulseInference
from precisionpulse.monitoring.drift import evaluate_drift
from precisionpulse.storage.db import TelemetryStore
from precisionpulse.streaming.pipeline import (
    SlidingWindowFeatureStore,
    verify_online_offline_parity,
)

app = FastAPI(
    title="PrecisionPulse PdM API",
    version=__version__,
    description="Multi-machine industrial predictive maintenance REST, Edge IoT & WebSocket telemetry service.",
)

inference = PrecisionPulseInference()
store = TelemetryStore()
stream_store = SlidingWindowFeatureStore(short_window_sec=60.0, long_window_sec=900.0)


class SimulateScoreRequest(BaseModel):
    machine_id: str = Field(default="VMC-MATSUURA-01")
    wear_vb_mm: float = Field(default=0.22)
    doc_mm: float = Field(default=1.5)
    feed_mm_rev: float = Field(default=0.5)
    material_code: int = Field(default=1)
    operation_id: int = Field(default=3)
    anomalous: bool = Field(default=False)
    faulty: bool = Field(default=False)
    log_to_db: bool = Field(default=False)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def serve_console() -> HTMLResponse:
    """Serve the bespoke PrecisionPulse SCADA telemetry console."""
    html_path = ROOT_DIR / "frontend" / "index.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="frontend/index.html not found")
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    fleet = load_fleet_config()
    return HealthResponse(
        status="ok",
        version=__version__,
        fleet_count=len(fleet),
        artifacts_ready={
            "vmc_wear_model": (ARTIFACTS_DIR / "vmc_wear_model.joblib").exists(),
            "bosch_cnc_model": (ARTIFACTS_DIR / "bosch_cnc_model.joblib").exists(),
            "bosch_1dcnn_onnx": (ARTIFACTS_DIR / "bosch_1dcnn.onnx").exists(),
            "spindle_unsupervised_model": (ARTIFACTS_DIR / "spindle_unsupervised_model.joblib").exists(),
            "onnx_benchmark": (ARTIFACTS_DIR / "onnx_benchmark.json").exists(),
        },
    )


@app.get("/v1/fleet")
def list_fleet() -> dict[str, Any]:
    return {"fleet": load_fleet_config()}


@app.get("/v1/training-report")
def get_training_report() -> dict[str, Any]:
    path = ARTIFACTS_DIR / "training_report.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="No training_report.json found. Run training first.")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/v1/ablation-report")
def get_ablation_report() -> dict[str, Any]:
    path = ARTIFACTS_DIR / "ablation_report.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="No ablation_report.json found. Run scripts/benchmark_ablation.py.")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/v1/onnx-report")
def get_onnx_report() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, fname in [("sklearn_vs_onnx", "onnx_benchmark.json"), ("pytorch_1dcnn_colab", "cnn_training_report.json")]:
        p = ARTIFACTS_DIR / fname
        if p.exists():
            out[key] = json.loads(p.read_text(encoding="utf-8"))
    if not out:
        raise HTTPException(status_code=404, detail="No ONNX benchmark reports found yet.")
    return out


@app.post("/v1/simulate-and-score")
def simulate_and_score(req: SimulateScoreRequest) -> dict[str, Any]:
    """Generate a live machine waveform, run DSP + ML + parity + sliding-window update, and return plot arrays."""
    try:
        spec = get_machine_spec(req.machine_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    fs = float(spec["sampling_rate_hz"])
    asset_class = spec["asset_class"]

    if asset_class == "vmc_milling":
        waves = simulate_vmc_cut_waveforms(req.wear_vb_mm, req.doc_mm, req.feed_mm_rev, req.material_code, fs=fs)
        pred = inference.predict_vmc_wear(waves, req.doc_mm, req.feed_mm_rev, req.material_code, fs=fs)
        primary_ch = "vib_spindle"
        score = pred["predicted_flank_wear_vb_mm"]
        rms_v, kurt_v = pred["dsp_summary"]["vib_spindle_rms"], pred["dsp_summary"]["vib_spindle_kurtosis"]
        summary = f"VMC flank wear VB={score:.3f} mm (RUL {pred['estimated_rul_pct']:.1f}%)"
    elif asset_class == "cnc_4axis":
        waves = simulate_bosch_cnc_waveforms(anomalous=req.anomalous, operation_id=req.operation_id, fs=fs)
        pred = inference.predict_cnc_anomaly(waves, operation_id=req.operation_id, fs=fs)
        primary_ch = "acc_z"
        score = pred["anomaly_probability"]
        rms_v, kurt_v = pred["dsp_summary"]["acc_z_rms"], pred["dsp_summary"]["acc_z_kurtosis"]
        summary = f"4-Axis CNC OP{req.operation_id:02d} anomaly prob={score:.1%}"
    else:
        waves = simulate_spindle_bearing_waveforms(faulty=req.faulty, fs=fs)
        pred = inference.predict_spindle_unsupervised(waves, fs=fs)
        primary_ch = "drive_end_acc"
        score = pred["anomaly_score"]
        rms_v, kurt_v = pred["dsp_summary"]["drive_end_rms"], pred["dsp_summary"]["drive_end_kurtosis"]
        summary = f"Spindle IsolationForest score={score:.3f}"

    win = stream_store.push(
        machine_id=req.machine_id,
        rms_energy=rms_v,
        peak_kurtosis=kurt_v,
        risk_score=score,
        is_critical=(pred["severity"] == "CRITICAL"),
    )
    parity = verify_online_offline_parity(waves, fs=fs)

    alert_id = None
    if req.log_to_db:
        alert_id = store.log_event(
            machine_id=req.machine_id,
            asset_class=asset_class,
            severity=pred["severity"],
            score=score,
            summary=summary,
            details={"prediction": pred, "streaming_window": win},
        )

    sig = waves[primary_ch]
    freqs, amps = compute_fft_spectrum(sig, fs=fs)
    peak_freq = float(freqs[int(np.argmax(amps))])
    step = max(1, len(sig) // 400)
    f_step = max(1, len(freqs) // 300)

    return {
        "machine_id": req.machine_id,
        "asset_class": asset_class,
        "fs_hz": fs,
        "primary_channel": primary_ch,
        "summary": summary,
        "alert_id": alert_id,
        "prediction": pred,
        "streaming_window": win,
        "parity": parity,
        "peak_freq_hz": peak_freq,
        "t_axis": (np.arange(0, len(sig), step) / fs).round(4).tolist(),
        "waveform": sig[::step].round(4).tolist(),
        "fft_freqs": freqs[::f_step].round(2).tolist(),
        "fft_amps": amps[::f_step].round(5).tolist(),
    }


@app.post("/v1/predict/vmc-wear", response_model=GenericPredictionResponse)
def predict_vmc_wear(req: VmcPredictRequest) -> GenericPredictionResponse:
    try:
        res = inference.predict_vmc_wear(
            channels=req.channels,
            doc_mm=req.doc_mm,
            feed_mm_rev=req.feed_mm_rev,
            material_code=req.material_code,
            fs=req.sampling_rate_hz,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    stream_store.push(
        machine_id=req.machine_id,
        rms_energy=res["dsp_summary"]["vib_spindle_rms"],
        peak_kurtosis=res["dsp_summary"]["vib_spindle_kurtosis"],
        risk_score=res["predicted_flank_wear_vb_mm"],
        is_critical=(res["severity"] == "CRITICAL"),
    )
    summary = f"VMC flank wear VB={res['predicted_flank_wear_vb_mm']:.3f} mm (RUL {res['estimated_rul_pct']:.1f}%)"
    alert_id = store.log_event(
        machine_id=req.machine_id,
        asset_class="vmc_milling",
        severity=res["severity"],
        score=res["predicted_flank_wear_vb_mm"],
        summary=summary,
        details=res,
    )
    return GenericPredictionResponse(
        machine_id=req.machine_id,
        asset_class="vmc_milling",
        alert_id=alert_id,
        result=res,
    )


@app.post("/v1/predict/cnc-anomaly", response_model=GenericPredictionResponse)
def predict_cnc_anomaly(req: CncAnomalyRequest) -> GenericPredictionResponse:
    try:
        res = inference.predict_cnc_anomaly(
            channels=req.channels,
            operation_id=req.operation_id,
            fs=req.sampling_rate_hz,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    stream_store.push(
        machine_id=req.machine_id,
        rms_energy=res["dsp_summary"]["acc_z_rms"],
        peak_kurtosis=res["dsp_summary"]["acc_z_kurtosis"],
        risk_score=res["anomaly_probability"],
        is_critical=(res["severity"] == "CRITICAL"),
    )
    summary = f"4-Axis CNC OP{req.operation_id:02d} anomaly prob={res['anomaly_probability']:.2%}"
    alert_id = store.log_event(
        machine_id=req.machine_id,
        asset_class="cnc_4axis",
        severity=res["severity"],
        score=res["anomaly_probability"],
        summary=summary,
        details=res,
    )
    return GenericPredictionResponse(
        machine_id=req.machine_id,
        asset_class="cnc_4axis",
        alert_id=alert_id,
        result=res,
    )


@app.post("/v1/predict/unsupervised", response_model=GenericPredictionResponse)
def predict_unsupervised(req: SpindleUnsupervisedRequest) -> GenericPredictionResponse:
    try:
        res = inference.predict_spindle_unsupervised(
            channels=req.channels,
            fs=req.sampling_rate_hz,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    stream_store.push(
        machine_id=req.machine_id,
        rms_energy=res["dsp_summary"]["drive_end_rms"],
        peak_kurtosis=res["dsp_summary"]["drive_end_kurtosis"],
        risk_score=res["anomaly_score"],
        is_critical=(res["severity"] == "CRITICAL"),
    )
    summary = f"Spindle unsupervised anomaly score={res['anomaly_score']:.3f}"
    alert_id = store.log_event(
        machine_id=req.machine_id,
        asset_class="rotating_spindle",
        severity=res["severity"],
        score=res["anomaly_score"],
        summary=summary,
        details=res,
    )
    return GenericPredictionResponse(
        machine_id=req.machine_id,
        asset_class="rotating_spindle",
        alert_id=alert_id,
        result=res,
    )


@app.post("/v1/ingest/edge", response_model=EdgeIngestResponse)
def ingest_edge_packet(req: EdgeIngestRequest) -> EdgeIngestResponse:
    """Ingest live tri-axial vibration packets from ESP32+MPU6050 or MQTT bridge."""
    try:
        res = inference.predict_cnc_anomaly(
            channels=req.channels,
            operation_id=req.operation_id,
            fs=req.sampling_rate_hz,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    win = stream_store.push(
        machine_id=req.machine_id,
        rms_energy=res["dsp_summary"]["acc_z_rms"],
        peak_kurtosis=res["dsp_summary"]["acc_z_kurtosis"],
        risk_score=res["anomaly_probability"],
        is_critical=(res["severity"] == "CRITICAL"),
    )
    summary = (
        f"Edge packet OP{req.operation_id:02d} prob={res['anomaly_probability']:.2%} "
        f"| 1m-RMS={win['rms_mean_1m']:.3f} (vel={win['rms_velocity_ratio']:.2f}x)"
    )
    alert_id = store.log_event(
        machine_id=req.machine_id,
        asset_class="cnc_4axis",
        severity=res["severity"],
        score=res["anomaly_probability"],
        summary=summary,
        details={"inference": res, "streaming_window": win},
    )
    return EdgeIngestResponse(
        machine_id=req.machine_id,
        asset_class="cnc_4axis",
        alert_id=alert_id,
        result=res,
        streaming_window=win,
    )


@app.get("/v1/streaming/state/{machine_id}")
def get_streaming_state(machine_id: str) -> dict[str, Any]:
    return stream_store.get_window_features(machine_id)


@app.get("/v1/alerts")
def get_alerts(machine_id: str | None = None, limit: int = 50) -> dict[str, Any]:
    return {"alerts": store.list_events(machine_id=machine_id, limit=limit)}


@app.post("/v1/drift")
def check_drift(req: DriftCheckRequest) -> dict[str, Any]:
    baseline_map = {
        "vmc_milling": ARTIFACTS_DIR / "vmc_baseline.csv",
        "cnc_4axis": ARTIFACTS_DIR / "bosch_baseline.csv",
        "rotating_spindle": ARTIFACTS_DIR / "spindle_baseline.csv",
    }
    bpath = baseline_map.get(req.asset_class)
    if bpath is None or not bpath.exists():
        raise HTTPException(status_code=404, detail=f"Baseline not found for asset_class={req.asset_class}")
    ref_df = pd.read_csv(bpath)
    cur_df = pd.DataFrame(req.current_records)
    return evaluate_drift(ref_df, cur_df)


@app.websocket("/ws/telemetry/{machine_id}")
async def websocket_telemetry(websocket: WebSocket, machine_id: str) -> None:
    """Streams live simulated machine telemetry & real-time inference every 1.5 seconds."""
    await websocket.accept()
    try:
        spec = get_machine_spec(machine_id)
    except KeyError:
        await websocket.send_json({"error": f"Unknown machine_id: {machine_id}"})
        await websocket.close()
        return

    step = 0
    try:
        while True:
            step += 1
            asset_class = spec["asset_class"]
            if asset_class == "vmc_milling":
                vb = min(0.08 + 0.03 * (step % 18), 0.62)
                waves = simulate_vmc_cut_waveforms(wear_vb_mm=vb)
                pred = inference.predict_vmc_wear(waves)
                win = stream_store.push(
                    machine_id,
                    pred["dsp_summary"]["vib_spindle_rms"],
                    pred["dsp_summary"]["vib_spindle_kurtosis"],
                    pred["predicted_flank_wear_vb_mm"],
                    pred["severity"] == "CRITICAL",
                )
            elif asset_class == "cnc_4axis":
                anomalous = (step % 6) == 0
                waves = simulate_bosch_cnc_waveforms(anomalous=anomalous, operation_id=step % 15)
                pred = inference.predict_cnc_anomaly(waves, operation_id=step % 15)
                win = stream_store.push(
                    machine_id,
                    pred["dsp_summary"]["acc_z_rms"],
                    pred["dsp_summary"]["acc_z_kurtosis"],
                    pred["anomaly_probability"],
                    pred["severity"] == "CRITICAL",
                )
            else:
                faulty = (step % 5) == 0
                waves = simulate_spindle_bearing_waveforms(faulty=faulty)
                pred = inference.predict_spindle_unsupervised(waves)
                win = stream_store.push(
                    machine_id,
                    pred["dsp_summary"]["drive_end_rms"],
                    pred["dsp_summary"]["drive_end_kurtosis"],
                    pred["anomaly_score"],
                    pred["severity"] == "CRITICAL",
                )

            await websocket.send_json(
                {
                    "step": step,
                    "machine_id": machine_id,
                    "asset_class": asset_class,
                    "prediction": pred,
                    "streaming_window": win,
                }
            )
            await asyncio.sleep(1.5)
    except WebSocketDisconnect:
        return
