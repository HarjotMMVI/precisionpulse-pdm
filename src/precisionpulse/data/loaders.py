"""Real industrial dataset loaders: NASA/UC Berkeley Milling Wear, Bosch CNC Machining, CWRU Bearing."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.io import loadmat

from precisionpulse.features.dsp import extract_multichannel_features

NASA_CHANNELS = ("smcAC", "smcDC", "vib_table", "vib_spindle", "AE_table", "AE_spindle")
BOSCH_CHANNELS = ("acc_x", "acc_y", "acc_z")


@dataclass
class DatasetBundle:
    X: pd.DataFrame
    y: np.ndarray
    groups: np.ndarray
    task: str
    source_name: str
    metadata: dict[str, Any]


def load_nasa_milling_mat(mat_path: str | Path, fs: float = 250.0) -> DatasetBundle:
    """Parse real NASA / UC Berkeley Matsuura MC-510V Milling Wear (`mill.mat`).

    Extracts stable cutting-window DSP features from all 6 channels (AC/DC spindle current,
    table/spindle vibration, table/spindle acoustic emission) + cutting parameters
    (DOC, feed, material). Drops runs without microscope flank-wear (`VB`) labels.
    """
    mat_path = Path(mat_path)
    if not mat_path.exists():
        raise FileNotFoundError(f"NASA milling file not found: {mat_path}")

    raw = loadmat(str(mat_path))
    mill = raw["mill"][0]

    rows: list[dict[str, float]] = []
    targets: list[float] = []
    groups: list[int] = []

    for run in mill:
        vb_arr = np.asarray(run["VB"]).ravel()
        if vb_arr.size == 0 or np.isnan(vb_arr[0]):
            continue
        vb = float(vb_arr[0])
        case_id = int(np.asarray(run["case"]).ravel()[0])
        doc = float(np.asarray(run["DOC"]).ravel()[0])
        feed = float(np.asarray(run["feed"]).ravel()[0])
        material = float(np.asarray(run["material"]).ravel()[0])

        channels: dict[str, np.ndarray] = {}
        for ch in NASA_CHANNELS:
            sig = np.asarray(run[ch], dtype=np.float64).ravel()
            # Trim entry/exit transients (keep stable middle 60% of the cut)
            n = sig.size
            start, end = int(0.2 * n), int(0.8 * n)
            channels[ch] = sig[start:end] if end - start >= 32 else sig

        feats = extract_multichannel_features(
            channels=channels,
            fs=fs,
            metadata={"DOC_mm": doc, "feed_mm_rev": feed, "material_code": material},
        )
        rows.append(feats)
        targets.append(vb)
        groups.append(case_id)

    df = pd.DataFrame(rows)
    return DatasetBundle(
        X=df,
        y=np.asarray(targets, dtype=np.float64),
        groups=np.asarray(groups, dtype=np.int64),
        task="regression_vb_mm",
        source_name="NASA / UC Berkeley Milling Wear (Matsuura MC-510V)",
        metadata={"n_runs": len(df), "n_cases": int(len(set(groups))), "fs_hz": fs},
    )


def load_bosch_cnc_directory(
    bosch_dir: str | Path,
    fs: float = 2000.0,
    max_files: int | None = None,
) -> DatasetBundle:
    """Parse real Bosch CNC Machining dataset directory (`M01..M03/OP00..OP14/{good,bad}`).

    Supports both official HDF5 (`.h5`) files from github.com/boschresearch/CNC_Machining
    and CSV mirrors from Kaggle.
    """
    bosch_dir = Path(bosch_dir)
    if not bosch_dir.exists():
        raise FileNotFoundError(f"Bosch CNC directory not found: {bosch_dir}")

    candidates = sorted(list(bosch_dir.rglob("*.h5")) + list(bosch_dir.rglob("*.csv")))
    if not candidates:
        raise FileNotFoundError(f"No .h5 or .csv vibration files found under {bosch_dir}")
    if max_files is not None:
        candidates = candidates[:max_files]

    rows: list[dict[str, float]] = []
    labels: list[int] = []
    groups: list[str] = []

    for fpath in candidates:
        parts_lower = [p.lower() for p in fpath.parts]
        if "bad" in parts_lower:
            label = 1
        elif "good" in parts_lower:
            label = 0
        else:
            continue

        machine_group = next((p for p in fpath.parts if p.upper().startswith("M0")), "M00")
        op_code = next((p for p in fpath.parts if p.upper().startswith("OP")), "OP00")
        op_num = int(op_code[2:]) if op_code[2:].isdigit() else 0

        if fpath.suffix.lower() == ".h5":
            import h5py

            with h5py.File(fpath, "r") as hf:
                vib = np.asarray(hf["vibration_data"], dtype=np.float64)
        else:
            vib = pd.read_csv(fpath).iloc[:, :3].to_numpy(dtype=np.float64)

        if vib.ndim != 2 or vib.shape[1] < 3 or vib.shape[0] < 64:
            continue

        channels = {
            "acc_x": vib[:, 0],
            "acc_y": vib[:, 1],
            "acc_z": vib[:, 2],
        }
        feats = extract_multichannel_features(
            channels=channels,
            fs=fs,
            metadata={"operation_id": float(op_num)},
        )
        rows.append(feats)
        labels.append(label)
        groups.append(f"{machine_group}_{op_code}")

    df = pd.DataFrame(rows)
    return DatasetBundle(
        X=df,
        y=np.asarray(labels, dtype=np.int64),
        groups=np.asarray(groups),
        task="classification_anomaly",
        source_name="Bosch CNC Machining Dataset (M01-M03, 2 kHz Tri-Axial)",
        metadata={"n_passes": len(df), "anomaly_rate": float(np.mean(labels)), "fs_hz": fs},
    )
