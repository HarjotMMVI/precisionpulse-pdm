"""Physics-grounded multi-machine vibration, current, and acoustic waveform simulator.

Used for:
1. Instant offline development, CI testing, and live WebSocket streaming demos.
2. Generating realistic synthetic baselines matching the exact channel schemas and
   sampling rates of Matsuura MC-510V (250 Hz), Bosch 4-Axis CNC (2000 Hz), and
   CWRU/Precision Spindle Bearings (12000 Hz) before real multi-GB datasets are mounted.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from precisionpulse.data.loaders import DatasetBundle
from precisionpulse.features.dsp import extract_multichannel_features


def simulate_vmc_cut_waveforms(
    wear_vb_mm: float,
    doc_mm: float = 1.5,
    feed_mm_rev: float = 0.5,
    material_code: int = 1,
    fs: float = 250.0,
    n_samples: int = 1024,
    rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray]:
    """Generate 6-channel Matsuura MC-510V waveforms whose harmonics & impact energy scale with VB."""
    rng = rng or np.random.default_rng()
    t = np.arange(n_samples) / fs
    wear_ratio = float(np.clip(wear_vb_mm / 0.45, 0.0, 2.0))
    load_scale = (0.7 + 0.35 * doc_mm) * (0.8 + 0.6 * feed_mm_rev) * (1.0 if material_code == 1 else 1.2)

    # Spindle tooth-pass frequency + rising chatter harmonics as carbide insert wears
    tooth_pass = 27.5
    chatter = 82.0

    smc_ac = (
        (1.6 + 1.4 * wear_ratio) * load_scale * np.sin(2 * np.pi * 50.0 * t)
        + 0.35 * wear_ratio * np.sin(2 * np.pi * tooth_pass * t)
        + rng.normal(0, 0.15 + 0.1 * wear_ratio, n_samples)
    )
    smc_dc = (
        (2.1 + 1.8 * wear_ratio) * load_scale
        + 0.25 * np.sin(2 * np.pi * 8.0 * t)
        + rng.normal(0, 0.08 + 0.06 * wear_ratio, n_samples)
    )
    vib_spindle = (
        (0.25 + 0.75 * wear_ratio) * np.sin(2 * np.pi * tooth_pass * t)
        + (0.08 + 0.95 * (wear_ratio**1.5)) * np.sin(2 * np.pi * chatter * t)
        + rng.normal(0, 0.10 + 0.25 * wear_ratio, n_samples)
    )
    vib_table = 0.65 * vib_spindle + rng.normal(0, 0.08, n_samples)

    # High-frequency acoustic emission bursts increase sharply under severe flank wear
    impulses = rng.binomial(1, min(0.01 + 0.06 * wear_ratio, 0.25), n_samples) * rng.uniform(
        0.5, 2.2 * (0.3 + wear_ratio), n_samples
    )
    ae_spindle = (
        (0.15 + 0.55 * wear_ratio) * np.abs(np.sin(2 * np.pi * 95.0 * t))
        + impulses
        + rng.normal(0, 0.05 + 0.08 * wear_ratio, n_samples)
    )
    ae_table = 0.7 * ae_spindle + rng.normal(0, 0.04, n_samples)

    return {
        "smcAC": smc_ac,
        "smcDC": smc_dc,
        "vib_table": vib_table,
        "vib_spindle": vib_spindle,
        "AE_table": ae_table,
        "AE_spindle": ae_spindle,
    }


def simulate_bosch_cnc_waveforms(
    anomalous: bool = False,
    operation_id: int = 3,
    fs: float = 2000.0,
    n_samples: int = 2048,
    rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray]:
    """Generate 2 kHz tri-axial accelerometer waveforms matching Bosch 4-axis CNC M01-M03."""
    rng = rng or np.random.default_rng()
    t = np.arange(n_samples) / fs
    base_freq = 120.0 + 18.0 * (operation_id % 8)
    severity = rng.uniform(0.9, 1.8) if anomalous else 0.0

    def axis_sig(phase: float, scale: float) -> np.ndarray:
        sig = (
            scale * np.sin(2 * np.pi * base_freq * t + phase)
            + 0.35 * scale * np.sin(2 * np.pi * (2 * base_freq) * t)
            + rng.normal(0, 0.18 + 0.25 * severity, n_samples)
        )
        if anomalous:
            # Chatter + impulsive tool chipping spikes in high-frequency band (550-850 Hz)
            sig += 0.9 * severity * np.sin(2 * np.pi * (620.0 + 25 * phase) * t)
            spikes = rng.binomial(1, 0.015, n_samples) * rng.normal(0, 3.2 * severity, n_samples)
            sig += spikes
        return sig

    return {
        "acc_x": axis_sig(0.0, 0.8),
        "acc_y": axis_sig(1.1, 0.7),
        "acc_z": axis_sig(2.2, 1.0),
    }


def simulate_spindle_bearing_waveforms(
    faulty: bool = False,
    fs: float = 12000.0,
    n_samples: int = 2048,
    rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray]:
    """Generate 12 kHz rotating spindle/bearing waveforms (healthy vs inner/outer-race impact fault)."""
    rng = rng or np.random.default_rng()
    t = np.arange(n_samples) / fs
    shaft_hz = 30.0  # 1800 RPM
    bpfo_hz = 107.4  # Ball Pass Frequency Outer race

    de = 0.25 * np.sin(2 * np.pi * shaft_hz * t) + rng.normal(0, 0.08, n_samples)
    fe = 0.20 * np.sin(2 * np.pi * shaft_hz * t + 0.7) + rng.normal(0, 0.07, n_samples)

    if faulty:
        # Modulated high-frequency resonance bursts at bearing fault frequency
        envelope = 0.5 * (1.0 + np.sin(2 * np.pi * bpfo_hz * t)) ** 4
        de += 1.4 * envelope * np.sin(2 * np.pi * 3400.0 * t) + rng.normal(0, 0.25, n_samples)
        fe += 0.8 * envelope * np.sin(2 * np.pi * 3400.0 * t) + rng.normal(0, 0.15, n_samples)

    return {"drive_end_acc": de, "fan_end_acc": fe}


def build_demo_vmc_dataset(n_cases: int = 16, runs_per_case: int = 12, seed: int = 42) -> DatasetBundle:
    rng = np.random.default_rng(seed)
    rows, targets, groups = [], [], []
    for case_id in range(1, n_cases + 1):
        doc = 0.75 if case_id % 2 == 0 else 1.5
        feed = 0.25 if case_id % 4 < 2 else 0.5
        material = 1 if case_id <= n_cases // 2 else 2
        vb_seq = np.linspace(0.02, rng.uniform(0.48, 0.78), runs_per_case)
        for vb in vb_seq:
            vb_noisy = float(np.clip(vb + rng.normal(0, 0.015), 0.0, 1.0))
            waves = simulate_vmc_cut_waveforms(vb_noisy, doc, feed, material, rng=rng)
            feats = extract_multichannel_features(
                waves,
                fs=250.0,
                metadata={"DOC_mm": doc, "feed_mm_rev": feed, "material_code": float(material)},
            )
            rows.append(feats)
            targets.append(vb_noisy)
            groups.append(case_id)
    return DatasetBundle(
        X=pd.DataFrame(rows),
        y=np.asarray(targets, dtype=np.float64),
        groups=np.asarray(groups, dtype=np.int64),
        task="regression_vb_mm",
        source_name="Physics-Grounded VMC Demo (Matsuura MC-510V Schema)",
        metadata={"n_runs": len(rows), "n_cases": n_cases, "fs_hz": 250.0, "mode": "demo"},
    )


def build_demo_bosch_dataset(n_passes: int = 240, seed: int = 42) -> DatasetBundle:
    rng = np.random.default_rng(seed)
    rows, labels, groups = [], [], []
    machines = ["M01", "M02", "M03"]
    for i in range(n_passes):
        machine = machines[i % 3]
        op = i % 15
        anomalous = bool(rng.random() < 0.18)
        waves = simulate_bosch_cnc_waveforms(anomalous=anomalous, operation_id=op, rng=rng)
        feats = extract_multichannel_features(waves, fs=2000.0, metadata={"operation_id": float(op)})
        rows.append(feats)
        labels.append(int(anomalous))
        groups.append(f"{machine}_OP{op:02d}")
    return DatasetBundle(
        X=pd.DataFrame(rows),
        y=np.asarray(labels, dtype=np.int64),
        groups=np.asarray(groups),
        task="classification_anomaly",
        source_name="Physics-Grounded Bosch 4-Axis CNC Demo (M01-M03 Schema)",
        metadata={"n_passes": len(rows), "anomaly_rate": float(np.mean(labels)), "fs_hz": 2000.0, "mode": "demo"},
    )


def build_demo_spindle_baseline(n_healthy: int = 160, n_faulty: int = 40, seed: int = 42) -> DatasetBundle:
    rng = np.random.default_rng(seed)
    rows, labels, groups = [], [], []
    for i in range(n_healthy + n_faulty):
        faulty = i >= n_healthy
        waves = simulate_spindle_bearing_waveforms(faulty=faulty, rng=rng)
        feats = extract_multichannel_features(waves, fs=12000.0)
        rows.append(feats)
        labels.append(int(faulty))
        groups.append(i // 10)
    return DatasetBundle(
        X=pd.DataFrame(rows),
        y=np.asarray(labels, dtype=np.int64),
        groups=np.asarray(groups),
        task="unsupervised_anomaly",
        source_name="Physics-Grounded Precision Spindle Bearing Demo (12 kHz Schema)",
        metadata={"n_windows": len(rows), "fs_hz": 12000.0, "mode": "demo"},
    )
