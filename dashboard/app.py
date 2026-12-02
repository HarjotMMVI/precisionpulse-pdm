"""PrecisionPulse PdM v2.0 — Live Industrial Command Center (Streamlit + Plotly).

Run:
    streamlit run dashboard/app.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from precisionpulse.config import ARTIFACTS_DIR, load_fleet_config  # noqa: E402
from precisionpulse.data.simulator import (  # noqa: E402
    simulate_bosch_cnc_waveforms,
    simulate_spindle_bearing_waveforms,
    simulate_vmc_cut_waveforms,
)
from precisionpulse.features.dsp import compute_fft_spectrum  # noqa: E402
from precisionpulse.models.inference import PrecisionPulseInference  # noqa: E402
from precisionpulse.monitoring.drift import evaluate_drift  # noqa: E402
from precisionpulse.storage.db import TelemetryStore  # noqa: E402
from precisionpulse.streaming.pipeline import (  # noqa: E402
    SlidingWindowFeatureStore,
    verify_online_offline_parity,
)

st.set_page_config(
    page_title="PrecisionPulse PdM v2.0 — Industrial Command Center",
    page_icon="⚙️",
    layout="wide",
)

API_URL = os.getenv("PRECISIONPULSE_API_URL", "http://localhost:8000")


@st.cache_resource
def get_engine() -> tuple[PrecisionPulseInference, TelemetryStore, SlidingWindowFeatureStore]:
    return PrecisionPulseInference(), TelemetryStore(), SlidingWindowFeatureStore()


engine, store, stream_store = get_engine()
fleet = load_fleet_config()
fleet_by_id = {m["machine_id"]: m for m in fleet}

st.title("⚙️ PrecisionPulse PdM v2.0 — Industrial Command Center")
st.caption(
    "Multi-machine precision-engineering PdM: VMC Matsuura MC-510V (NASA Milling) · "
    "Bosch 4-Axis CNC (M01–M03) · High-Speed Spindle (Zero-Label Unsupervised) · ESP32 Edge IoT & Sliding-Window Stream."
)

# ---------------- Sidebar: Shop-Floor Asset Selector ----------------
with st.sidebar:
    st.header("Shop-Floor Asset")
    selected_id = st.selectbox(
        "Select Machine",
        options=list(fleet_by_id.keys()),
        format_func=lambda mid: f"{mid} — {fleet_by_id[mid]['name']}",
    )
    machine = fleet_by_id[selected_id]
    st.markdown(f"**Location:** {machine['location']}")
    st.markdown(f"**Sampling Rate:** `{machine['sampling_rate_hz']} Hz`")
    st.markdown(f"**Dataset Schema:** {machine['dataset_source']}")
    st.divider()

    st.subheader("Live Signal Scenario")
    if machine["asset_class"] == "vmc_milling":
        sim_vb = st.slider("Simulated Flank Wear VB [mm]", 0.02, 0.70, 0.22, step=0.02)
        doc_mm = st.select_slider("Depth of Cut [mm]", options=[0.75, 1.5], value=1.5)
        feed_mm = st.select_slider("Feed Rate [mm/rev]", options=[0.25, 0.5], value=0.5)
        mat_label = st.radio("Workpiece Material", ["Cast Iron (1)", "Steel (2)"], horizontal=True)
        mat_code = 1 if "Cast Iron" in mat_label else 2
    elif machine["asset_class"] == "cnc_4axis":
        op_id = st.slider("CNC Operation (OP00–OP14)", 0, 14, 3)
        inject_fault = st.toggle("Inject Chatter / Tool-Chipping Anomaly", value=False)
    else:
        inject_bearing = st.toggle("Inject Outer-Race Bearing Fault (BPFO)", value=False)

    log_to_db = st.button("Capture & Log Telemetry Snapshot", type="primary", use_container_width=True)

tab_live, tab_edge, tab_roi, tab_drift, tab_bench, tab_alerts = st.tabs(
    [
        "Live Waveform & FFT",
        "Edge IoT & Sliding-Window Stream",
        "Cost-Aware ROI",
        "Sensor Drift (PSI/KS)",
        "Benchmarks & Ablations",
        "SQLite Audit Log",
    ]
)

# Generate live waveform window matching selected real-world machine schema
rng = np.random.default_rng()
if machine["asset_class"] == "vmc_milling":
    waveforms = simulate_vmc_cut_waveforms(sim_vb, doc_mm, feed_mm, mat_code, fs=machine["sampling_rate_hz"], rng=rng)
    pred = engine.predict_vmc_wear(waveforms, doc_mm, feed_mm, mat_code, fs=machine["sampling_rate_hz"])
    primary_channel = "vib_spindle"
    score_for_db = pred["predicted_flank_wear_vb_mm"]
    rms_for_stream = pred["dsp_summary"]["vib_spindle_rms"]
    kurt_for_stream = pred["dsp_summary"]["vib_spindle_kurtosis"]
    summary_for_db = f"VMC VB={pred['predicted_flank_wear_vb_mm']:.3f} mm (RUL {pred['estimated_rul_pct']:.1f}%)"
elif machine["asset_class"] == "cnc_4axis":
    waveforms = simulate_bosch_cnc_waveforms(anomalous=inject_fault, operation_id=op_id, fs=machine["sampling_rate_hz"], rng=rng)
    pred = engine.predict_cnc_anomaly(waveforms, operation_id=op_id, fs=machine["sampling_rate_hz"])
    primary_channel = "acc_z"
    score_for_db = pred["anomaly_probability"]
    rms_for_stream = pred["dsp_summary"]["acc_z_rms"]
    kurt_for_stream = pred["dsp_summary"]["acc_z_kurtosis"]
    summary_for_db = f"Bosch CNC OP{op_id:02d} anomaly prob={pred['anomaly_probability']:.1%}"
else:
    waveforms = simulate_spindle_bearing_waveforms(faulty=inject_bearing, fs=machine["sampling_rate_hz"], rng=rng)
    pred = engine.predict_spindle_unsupervised(waveforms, fs=machine["sampling_rate_hz"])
    primary_channel = "drive_end_acc"
    score_for_db = pred["anomaly_score"]
    rms_for_stream = pred["dsp_summary"]["drive_end_rms"]
    kurt_for_stream = pred["dsp_summary"]["drive_end_kurtosis"]
    summary_for_db = f"Spindle IsolationForest score={pred['anomaly_score']:.3f}"

win_state = stream_store.push(
    machine_id=selected_id,
    rms_energy=rms_for_stream,
    peak_kurtosis=kurt_for_stream,
    risk_score=score_for_db,
    is_critical=(pred["severity"] == "CRITICAL"),
)

if log_to_db:
    aid = store.log_event(
        machine_id=selected_id,
        asset_class=machine["asset_class"],
        severity=pred["severity"],
        score=score_for_db,
        summary=summary_for_db,
        details={"prediction": pred, "streaming_window": win_state},
    )
    st.sidebar.success(f"Logged event #{aid} to SQLite.")

# ---------------- Tab 1: Live Waveform & FFT Inference ----------------
with tab_live:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Asset Health", pred["severity"])
    if machine["asset_class"] == "vmc_milling":
        c2.metric("Predicted Flank Wear (VB)", f"{pred['predicted_flank_wear_vb_mm']:.3f} mm", f"Limit {pred['wear_limit_vb_mm']} mm")
        c3.metric("Estimated RUL", f"{pred['estimated_rul_pct']:.1f}%")
    elif machine["asset_class"] == "cnc_4axis":
        c2.metric("Anomaly Probability", f"{pred['anomaly_probability']:.1%}")
        c3.metric("Cost-Optimal Threshold", f"{pred['cost_optimal_threshold']:.1%}")
    else:
        c2.metric("IsolationForest Score", f"{pred['anomaly_score']:.3f}")
        c3.metric("Healthy 97th-Pct Cutoff", f"{pred['baseline_threshold']:.3f}")
    c4.metric("DSP + Inference Latency", f"{pred['latency_ms']:.1f} ms")

    if pred["severity"] == "CRITICAL":
        st.error(f"**CRITICAL ALERT on {selected_id}:** {summary_for_db}. Schedule immediate tool/spindle inspection.")
    elif pred["severity"] == "WARNING":
        st.warning(f"**WARNING on {selected_id}:** {summary_for_db}. Plan preventive swap at next batch changeover.")
    else:
        st.success(f"**HEALTHY on {selected_id}:** {summary_for_db}. Operating within baseline envelope.")

    sig = waveforms[primary_channel]
    fs = float(machine["sampling_rate_hz"])
    t_axis = np.arange(len(sig)) / fs
    freqs, amps = compute_fft_spectrum(sig, fs=fs)

    col_w, col_f = st.columns(2)
    with col_w:
        fig_t = go.Figure(go.Scatter(x=t_axis[:512], y=sig[:512], mode="lines", line=dict(color="#1f77b4", width=1.4)))
        fig_t.update_layout(
            title=f"Live Time-Domain Waveform ({primary_channel})",
            xaxis_title="Time [s]",
            yaxis_title="Amplitude",
            height=330,
            margin=dict(l=10, r=10, t=45, b=35),
        )
        st.plotly_chart(fig_t, use_container_width=True)

    with col_f:
        fig_fft = go.Figure(go.Scatter(x=freqs, y=amps, mode="lines", fill="tozeroy", line=dict(color="#d62728", width=1.4)))
        fig_fft.update_layout(
            title=f"One-Sided FFT Frequency Spectrum ({primary_channel}, fs={int(fs)} Hz)",
            xaxis_title="Frequency [Hz]",
            yaxis_title="Magnitude",
            height=330,
            margin=dict(l=10, r=10, t=45, b=35),
        )
        st.plotly_chart(fig_fft, use_container_width=True)

    st.subheader("Extracted DSP Indicators & Model Feature Drivers")
    d1, d2 = st.columns(2)
    with d1:
        st.json(pred["dsp_summary"])
    with d2:
        if pred.get("top_drivers"):
            st.dataframe(pd.DataFrame(pred["top_drivers"]), use_container_width=True, hide_index=True)
        else:
            st.info(f"Model source: `{pred['model_source']}`. Run `python -m precisionpulse.models.train --mode demo` to activate trained artifacts.")

# ---------------- Tab 2: Edge IoT & Sliding-Window Stream ----------------
with tab_edge:
    st.subheader(f"Real-Time 1m / 15m Sliding-Window Feature Store ({selected_id})")
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("1m / 15m Window Events", f"{win_state['events_1m']} / {win_state['events_15m']}")
    s2.metric("1m Rolling RMS", f"{win_state['rms_mean_1m']:.4f}")
    s3.metric("RMS Velocity Ratio (1m/15m)", f"{win_state['rms_velocity_ratio']:.2f}x")
    s4.metric("1m Critical Burst Rate", f"{win_state['critical_rate_1m']:.0%}")

    parity = verify_online_offline_parity(waveforms, fs=float(machine["sampling_rate_hz"]))
    if parity["parity_ok"]:
        st.success(
            f"**Online / Offline Feature Parity Verified:** {parity['features_checked']} DSP features match "
            f"within tolerance `{parity['tolerance']}` (max diff `{parity['max_abs_diff']:.2e}`)."
        )
    else:
        st.error(f"Parity mismatch on: {parity['mismatched_features']}")

    st.markdown("#### Hardware Edge Node Integration (ESP32 + MPU6050)")
    st.write(
        "Flash `edge/esp32_mpu6050/esp32_mpu6050.ino` onto a ~₹1,500 ESP32 + MPU6050 node (or run `edge/mqtt_ingestor.py`) "
        f"to stream live 500 Hz tri-axial vibration packets to `{API_URL}/v1/ingest/edge`."
    )

# ---------------- Tab 3: Cost-Aware ROI Calculator ----------------
with tab_roi:
    st.subheader("Shop-Floor Maintenance Economics & ROI Simulator")
    econ = machine["economics"]
    default_fn = list(econ.values())[0]
    default_fp = list(econ.values())[1]

    r1, r2, r3 = st.columns(3)
    downtime_cost = r1.number_input("Unplanned Downtime + Scrap Cost (INR)", min_value=5000, max_value=500000, value=int(default_fn), step=5000)
    swap_cost = r2.number_input("Preventive Insert / Inspection Cost (INR)", min_value=500, max_value=100000, value=int(default_fp), step=500)
    machines_count = r3.slider("Number of CNC / VMC Machines in Plant", 1, 50, 8)

    monthly_failures_prevented = machines_count * 1.2
    false_alarms = machines_count * 0.4
    net_monthly_savings = monthly_failures_prevented * (downtime_cost - swap_cost) - false_alarms * swap_cost

    m1, m2, m3 = st.columns(3)
    m1.metric("Cost Ratio (Miss vs. False Alarm)", f"{downtime_cost / max(swap_cost, 1):.1f}x")
    m2.metric("Est. Monthly Plant Savings", f"INR {net_monthly_savings:,.0f}")
    m3.metric("Est. Annualized Savings", f"INR {net_monthly_savings * 12:,.0f}")

# ---------------- Tab 4: Sensor Drift Monitor ----------------
with tab_drift:
    st.subheader("Population Stability Index (PSI) & KS Two-Sample Drift Monitor")
    baseline_files = {
        "vmc_milling": ARTIFACTS_DIR / "vmc_baseline.csv",
        "cnc_4axis": ARTIFACTS_DIR / "bosch_baseline.csv",
        "rotating_spindle": ARTIFACTS_DIR / "spindle_baseline.csv",
    }
    bpath = baseline_files[machine["asset_class"]]
    if not bpath.exists():
        st.warning("No baseline file found yet. Run `python -m precisionpulse.models.train --mode demo` to generate reference distributions.")
    else:
        ref_df = pd.read_csv(bpath)
        drift_scale = st.slider("Simulate Sensor Calibration Drift / Tool Material Shift", 0.0, 2.0, 0.0, step=0.1)
        cur_df = ref_df.sample(min(60, len(ref_df)), random_state=7).copy()
        if drift_scale > 0:
            for col in cur_df.columns[:8]:
                cur_df[col] = cur_df[col] * (1.0 + 0.25 * drift_scale) + 0.1 * drift_scale
        report = evaluate_drift(ref_df, cur_df)
        d1, d2, d3 = st.columns(3)
        d1.metric("Overall Drift Status", report["overall_status"])
        d2.metric("Features Checked", report["features_checked"])
        d3.metric("Drifted Features (PSI >= 0.25)", report["drifted_count"])
        st.dataframe(pd.DataFrame(report["top_features"]), use_container_width=True, hide_index=True)

# ---------------- Tab 5: GroupKFold Benchmarks & Ablations ----------------
with tab_bench:
    st.subheader("Leakage-Free GroupKFold Benchmarks, Ablations & ONNX Latency")
    rep_path = ARTIFACTS_DIR / "training_report.json"
    if not rep_path.exists():
        st.info("Run `python -m precisionpulse.models.train --mode demo` (or `--mode real`) to populate benchmarks.")
    else:
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        st.caption(f"Training mode: `{rep['mode']}`")
        for key, info in rep["models"].items():
            st.markdown(f"#### `{key}` — {info['source']}")
            if "benchmark" in info:
                st.dataframe(pd.DataFrame(info["benchmark"]), use_container_width=True, hide_index=True)
            else:
                st.json(info)

    abl_path = ARTIFACTS_DIR / "ablation_report.json"
    if abl_path.exists():
        st.markdown("#### Engineering Ablation Study (Time-Only vs. Full DSP + Cost Threshold)")
        st.json(json.loads(abl_path.read_text(encoding="utf-8")))
    else:
        st.caption("Run `python scripts/benchmark_ablation.py` to generate the ablation study report.")

    onnx_path = ARTIFACTS_DIR / "onnx_benchmark.json"
    if onnx_path.exists():
        st.markdown("#### ONNX Runtime CPU Latency Benchmark")
        st.json(json.loads(onnx_path.read_text(encoding="utf-8")))

# ---------------- Tab 6: SQLite Alert Audit Log ----------------
with tab_alerts:
    st.subheader("Persistent SQLite Telemetry & Alert Ledger")
    events = store.list_events(limit=50)
    if not events:
        st.info("No alerts logged yet. Click **Capture & Log Telemetry Snapshot** in the sidebar to record an event.")
    else:
        flat = [
            {
                "id": e["id"],
                "timestamp_utc": e["ts_utc"],
                "machine_id": e["machine_id"],
                "asset_class": e["asset_class"],
                "severity": e["severity"],
                "score": round(float(e["score"]), 4),
                "summary": e["summary"],
            }
            for e in events
        ]
        st.dataframe(pd.DataFrame(flat), use_container_width=True, hide_index=True)
