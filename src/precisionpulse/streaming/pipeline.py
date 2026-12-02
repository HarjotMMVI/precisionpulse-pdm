"""Real-time sliding-window streaming feature store & online/offline parity verifier.

Tracks per-machine 1-minute and 15-minute rolling windows of vibration energy (RMS),
impact kurtosis, anomaly rate, and degradation slope for live edge/WebSocket telemetry.
"""
from __future__ import annotations

import time
from collections import defaultdict, deque
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from precisionpulse.features.dsp import extract_multichannel_features


@dataclass
class TelemetryPoint:
    ts: float
    rms_energy: float
    peak_kurtosis: float
    risk_score: float
    is_critical: bool


class SlidingWindowFeatureStore:
    """In-memory per-machine 1m / 15m rolling window aggregator (Redis-compatible interface)."""

    def __init__(self, short_window_sec: float = 60.0, long_window_sec: float = 900.0) -> None:
        self.short_window_sec = short_window_sec
        self.long_window_sec = long_window_sec
        self._buffers: dict[str, deque[TelemetryPoint]] = defaultdict(deque)

    def _evict(self, machine_id: str, now: float) -> None:
        buf = self._buffers[machine_id]
        cutoff = now - self.long_window_sec
        while buf and buf[0].ts < cutoff:
            buf.popleft()

    def push(
        self,
        machine_id: str,
        rms_energy: float,
        peak_kurtosis: float,
        risk_score: float,
        is_critical: bool,
        ts: float | None = None,
    ) -> dict[str, Any]:
        now = float(ts if ts is not None else time.time())
        self._buffers[machine_id].append(
            TelemetryPoint(
                ts=now,
                rms_energy=float(rms_energy),
                peak_kurtosis=float(peak_kurtosis),
                risk_score=float(risk_score),
                is_critical=bool(is_critical),
            )
        )
        self._evict(machine_id, now)
        return self.get_window_features(machine_id, now=now)

    def get_window_features(self, machine_id: str, now: float | None = None) -> dict[str, Any]:
        now_ts = float(now if now is not None else time.time())
        self._evict(machine_id, now_ts)
        buf = list(self._buffers[machine_id])
        if not buf:
            return {
                "machine_id": machine_id,
                "events_1m": 0,
                "events_15m": 0,
                "rms_mean_1m": 0.0,
                "rms_mean_15m": 0.0,
                "rms_velocity_ratio": 1.0,
                "max_kurtosis_1m": 0.0,
                "critical_rate_1m": 0.0,
                "risk_slope_per_min": 0.0,
            }

        short_cutoff = now_ts - self.short_window_sec
        short_pts = [p for p in buf if p.ts >= short_cutoff] or [buf[-1]]

        rms_1m = float(np.mean([p.rms_energy for p in short_pts]))
        rms_15m = float(np.mean([p.rms_energy for p in buf]))
        velocity_ratio = rms_1m / max(rms_15m, 1e-9)
        max_kurt_1m = float(np.max([p.peak_kurtosis for p in short_pts]))
        crit_rate_1m = float(np.mean([1.0 if p.is_critical else 0.0 for p in short_pts]))

        # Linear trend of risk score over available 15m window (units: score / minute)
        if len(buf) >= 2 and (buf[-1].ts - buf[0].ts) > 1e-6:
            t_min = np.array([(p.ts - buf[0].ts) / 60.0 for p in buf], dtype=np.float64)
            y_risk = np.array([p.risk_score for p in buf], dtype=np.float64)
            slope = float(np.polyfit(t_min, y_risk, 1)[0])
        else:
            slope = 0.0

        return {
            "machine_id": machine_id,
            "events_1m": len(short_pts),
            "events_15m": len(buf),
            "rms_mean_1m": round(rms_1m, 4),
            "rms_mean_15m": round(rms_15m, 4),
            "rms_velocity_ratio": round(velocity_ratio, 4),
            "max_kurtosis_1m": round(max_kurt_1m, 4),
            "critical_rate_1m": round(crit_rate_1m, 4),
            "risk_slope_per_min": round(slope, 5),
        }


def verify_online_offline_parity(
    channels: Mapping[str, np.ndarray],
    fs: float,
    metadata: Mapping[str, float] | None = None,
    atol: float = 1e-9,
) -> dict[str, Any]:
    """Verify exact numerical parity between batch (offline) and live (online) DSP feature extraction."""
    offline_feats = extract_multichannel_features(channels, fs=fs, metadata=metadata)
    # Simulate JSON round-trip payload coming from an edge sensor or REST client
    online_channels = {k: np.asarray(list(map(float, np.asarray(v).ravel())), dtype=np.float64) for k, v in channels.items()}
    online_feats = extract_multichannel_features(online_channels, fs=fs, metadata=metadata)

    max_diff = 0.0
    mismatches: list[str] = []
    for k, v_off in offline_feats.items():
        v_on = online_feats[k]
        diff = abs(float(v_off) - float(v_on))
        max_diff = max(max_diff, diff)
        if diff > atol:
            mismatches.append(k)

    return {
        "parity_ok": len(mismatches) == 0,
        "features_checked": len(offline_feats),
        "max_abs_diff": float(max_diff),
        "tolerance": atol,
        "mismatched_features": mismatches,
    }
