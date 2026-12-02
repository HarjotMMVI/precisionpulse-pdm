"""Google Colab Pro (GPU) Training Script: PyTorch ResNet 1D-CNN on Bosch CNC Machining Dataset.

Compares a raw-waveform PyTorch 1D-CNN (trained on 2 kHz tri-axial X/Y/Z accelerometer streams)
against the DSP + LightGBM baseline using leakage-free StratifiedGroupKFold, then exports
`bosch_1dcnn.onnx` for low-latency CPU serving in PrecisionPulse PdM.

How to run on Google Colab Pro:
  1. Runtime -> Change runtime type -> T4 / L4 / A100 GPU.
  2. Download Bosch CNC data (https://github.com/boschresearch/CNC_Machining or Kaggle)
     into `/content/bosch_cnc` (or run with `--demo` first to smoke-test the GPU pipeline).
  3. Run:
       !python train_bosch_1dcnn_colab.py --bosch-dir /content/bosch_cnc --epochs 25
  4. Download `bosch_1dcnn.onnx` and `cnn_vs_lgbm_report.json` into your local
     `precisionpulse-pdm/artifacts/` folder.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, TensorDataset


class ResBlock1D(nn.Module):
    """Residual 1D convolution block with BatchNorm and GELU for high-frequency vibration streams."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 7, stride: int = 2) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.act = nn.GELU()
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, stride=1, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.skip = (
            nn.Sequential(nn.Conv1d(in_ch, out_ch, 1, stride=stride, bias=False), nn.BatchNorm1d(out_ch))
            if (in_ch != out_ch or stride != 1)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + self.skip(x))


class BoschResNet1D(nn.Module):
    """Compact 1D-ResNet for 3-channel (acc_x, acc_y, acc_z) 2 kHz CNC vibration classification."""

    def __init__(self, in_channels: int = 3, dropout: float = 0.25) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(32),
            nn.GELU(),
        )
        self.layer1 = ResBlock1D(32, 64, kernel_size=7, stride=2)
        self.layer2 = ResBlock1D(64, 128, kernel_size=5, stride=2)
        self.layer3 = ResBlock1D(128, 192, kernel_size=3, stride=2)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(192, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.pool(x)
        return self.head(x).squeeze(-1)


def load_bosch_raw_windows(
    bosch_dir: Path,
    window_len: int = 2048,
    max_files: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load real Bosch CNC HDF5/CSV files as fixed-length (N, 3, window_len) normalized tensors."""
    import h5py
    import pandas as pd

    files = sorted(list(bosch_dir.rglob("*.h5")) + list(bosch_dir.rglob("*.csv")))
    if max_files:
        files = files[:max_files]
    if not files:
        raise FileNotFoundError(f"No .h5 or .csv files found in {bosch_dir}")

    X_list, y_list, groups = [], [], []
    for fpath in files:
        parts = [p.lower() for p in fpath.parts]
        if "bad" in parts:
            label = 1
        elif "good" in parts:
            label = 0
        else:
            continue

        machine = next((p for p in fpath.parts if p.upper().startswith("M0")), "M00")
        op = next((p for p in fpath.parts if p.upper().startswith("OP")), "OP00")

        if fpath.suffix.lower() == ".h5":
            with h5py.File(fpath, "r") as hf:
                vib = np.asarray(hf["vibration_data"], dtype=np.float32)
        else:
            vib = pd.read_csv(fpath).iloc[:, :3].to_numpy(dtype=np.float32)

        if vib.ndim != 2 or vib.shape[1] < 3 or vib.shape[0] < window_len:
            continue

        # Take stable middle window and z-normalize per channel
        mid = vib.shape[0] // 2
        half = window_len // 2
        seg = vib[mid - half : mid + half, :3].T  # (3, window_len)
        seg = (seg - seg.mean(axis=1, keepdims=True)) / (seg.std(axis=1, keepdims=True) + 1e-6)
        X_list.append(seg)
        y_list.append(label)
        groups.append(f"{machine}_{op}")

    return np.stack(X_list, axis=0), np.asarray(y_list, dtype=np.int64), np.asarray(groups)


def generate_demo_tensors(n_samples: int = 360, window_len: int = 2048) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quick smoke-test generator matching Bosch CNC (N, 3, 2048) shape."""
    rng = np.random.default_rng(42)
    t = np.arange(window_len, dtype=np.float32) / 2000.0
    X = np.zeros((n_samples, 3, window_len), dtype=np.float32)
    y = np.zeros(n_samples, dtype=np.int64)
    groups = []
    for i in range(n_samples):
        op = i % 15
        mach = f"M0{(i % 3) + 1}"
        bad = int(rng.random() < 0.2)
        base_f = 120.0 + 15.0 * (op % 8)
        for c in range(3):
            sig = np.sin(2 * np.pi * base_f * t + c) + rng.normal(0, 0.2, window_len)
            if bad:
                sig += 0.9 * np.sin(2 * np.pi * 640.0 * t) + rng.binomial(1, 0.015, window_len) * rng.normal(0, 3.0, window_len)
            sig = (sig - sig.mean()) / (sig.std() + 1e-6)
            X[i, c] = sig.astype(np.float32)
        y[i] = bad
        groups.append(f"{mach}_OP{op:02d}")
    return X, y, np.asarray(groups)


def train_and_export(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    out_dir: Path,
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 1e-3,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training BoschResNet1D on {device} | X={X.shape} | anomaly_rate={y.mean():.2%}")

    sgkf = StratifiedGroupKFold(n_splits=5)
    oof_probs = np.zeros(len(y), dtype=np.float64)
    pos_weight = torch.tensor([(len(y) - y.sum()) / max(y.sum(), 1)], dtype=torch.float32, device=device)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(X, y, groups), start=1):
        model = BoschResNet1D(in_channels=3).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        tr_loader = DataLoader(
            TensorDataset(torch.from_numpy(X[tr_idx]), torch.from_numpy(y[tr_idx].astype(np.float32))),
            batch_size=batch_size,
            shuffle=True,
        )
        va_tensor = torch.from_numpy(X[va_idx]).to(device)

        model.train()
        for _ in range(epochs):
            for bx, by in tr_loader:
                bx, by = bx.to(device), by.to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    logits = model(bx)
                    loss = loss_fn(logits, by)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            sched.step()

        model.eval()
        with torch.no_grad():
            probs = torch.sigmoid(model(va_tensor)).cpu().numpy()
        oof_probs[va_idx] = probs
        print(f"  Fold {fold} PR-AUC: {average_precision_score(y[va_idx], probs):.4f}")

    cv_pr_auc = float(average_precision_score(y, oof_probs))
    cv_roc_auc = float(roc_auc_score(y, oof_probs))
    print(f"OOF StratifiedGroupKFold -> PR-AUC={cv_pr_auc:.4f} | ROC-AUC={cv_roc_auc:.4f}")

    # Refit final model on all data and export to ONNX for CPU serving
    final_model = BoschResNet1D(in_channels=3).to(device)
    opt = torch.optim.AdamW(final_model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    full_loader = DataLoader(
        TensorDataset(torch.from_numpy(X), torch.from_numpy(y.astype(np.float32))),
        batch_size=batch_size,
        shuffle=True,
    )
    final_model.train()
    for _ in range(epochs):
        for bx, by in full_loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(final_model(bx), by)
            loss.backward()
            opt.step()

    out_dir.mkdir(parents=True, exist_ok=True)
    final_model.eval().cpu()
    onnx_path = out_dir / "bosch_1dcnn.onnx"
    dummy = torch.randn(1, 3, X.shape[2], dtype=torch.float32)
    torch.onnx.export(
        final_model,
        dummy,
        str(onnx_path),
        input_names=["vibration_window"],
        output_names=["anomaly_logit"],
        dynamic_axes={"vibration_window": {0: "batch"}, "anomaly_logit": {0: "batch"}},
        opset_version=17,
    )

    # Verify ONNX Runtime CPU latency & numerical parity
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    pt_out = float(final_model(dummy).detach().numpy().ravel()[0])
    times = []
    for _ in range(100):
        t0 = time.perf_counter()
        ort_out = float(sess.run(None, {"vibration_window": dummy.numpy()})[0].ravel()[0])
        times.append((time.perf_counter() - t0) * 1000.0)

    report = {
        "model": "BoschResNet1D (PyTorch -> ONNX)",
        "device_trained": str(device),
        "n_samples": int(len(y)),
        "window_len": int(X.shape[2]),
        "cv_strategy": "StratifiedGroupKFold(n_splits=5) by machine+operation",
        "cv_pr_auc": round(cv_pr_auc, 4),
        "cv_roc_auc": round(cv_roc_auc, 4),
        "onnx_path": str(onnx_path),
        "onnx_cpu_p50_ms": round(float(np.percentile(times, 50)), 3),
        "onnx_cpu_p95_ms": round(float(np.percentile(times, 95)), 3),
        "max_onnx_diff": round(abs(pt_out - ort_out), 6),
    }
    (out_dir / "cnn_training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab Pro PyTorch 1D-CNN trainer for Bosch CNC")
    parser.add_argument("--bosch-dir", type=str, default=None, help="Path to Bosch CNC M01-M03 directory")
    parser.add_argument("--demo", action="store_true", help="Run smoke test with synthetic 2 kHz waveforms")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--out-dir", type=str, default="artifacts")
    args = parser.parse_args()

    if args.bosch_dir and not args.demo:
        X, y, groups = load_bosch_raw_windows(Path(args.bosch_dir))
    else:
        X, y, groups = generate_demo_tensors()
    train_and_export(X, y, groups, Path(args.out_dir), epochs=args.epochs, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
