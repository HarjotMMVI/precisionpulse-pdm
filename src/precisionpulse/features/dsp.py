"""Industrial DSP feature extraction for high-frequency vibration, current, and acoustic streams.

Extracts time-domain impact/energy indicators and Welch Power Spectral Density (PSD)
frequency-band features from multi-channel sensor arrays.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from scipy.signal import welch
from scipy.stats import kurtosis, skew

EPS = 1e-12


def extract_channel_features(
    signal: np.ndarray,
    fs: float,
    prefix: str,
) -> dict[str, float]:
    """Compute 12 time- and frequency-domain features from a 1D sensor waveform."""
    x = np.asarray(signal, dtype=np.float64).ravel()
    if x.size < 16:
        raise ValueError(f"Signal '{prefix}' too short ({x.size} samples); need at least 16.")

    # Remove DC offset for spectral & dynamic indicators while keeping raw mean
    mean_val = float(np.mean(x))
    x_ac = x - mean_val
    abs_x = np.abs(x_ac)

    rms = float(np.sqrt(np.mean(x_ac**2)) + EPS)
    peak = float(np.max(abs_x) + EPS)
    peak_to_peak = float(np.ptp(x_ac))
    mean_abs = float(np.mean(abs_x) + EPS)
    sqrt_mean_sqrt = float((np.mean(np.sqrt(abs_x)) ** 2) + EPS)

    crest_factor = peak / rms
    impulse_factor = peak / mean_abs
    clearance_factor = peak / sqrt_mean_sqrt
    kurt = float(kurtosis(x_ac, fisher=True, bias=False)) if np.std(x_ac) > EPS else 0.0
    skewness = float(skew(x_ac, bias=False)) if np.std(x_ac) > EPS else 0.0

    # Welch Power Spectral Density for stable frequency-domain estimates
    nperseg = min(256, x_ac.size)
    freqs, psd = welch(x_ac, fs=fs, nperseg=nperseg)
    total_power = float(np.sum(psd) + EPS)
    psd_norm = psd / total_power

    spectral_centroid = float(np.sum(freqs * psd_norm))
    spectral_entropy = float(-np.sum(psd_norm * np.log2(psd_norm + EPS)))
    dominant_freq = float(freqs[int(np.argmax(psd))])

    nyquist = fs / 2.0
    low_mask = freqs < (0.15 * nyquist)
    mid_mask = (freqs >= (0.15 * nyquist)) & (freqs < (0.50 * nyquist))
    high_mask = freqs >= (0.50 * nyquist)

    low_band_ratio = float(np.sum(psd[low_mask]) / total_power)
    mid_band_ratio = float(np.sum(psd[mid_mask]) / total_power)
    high_band_ratio = float(np.sum(psd[high_mask]) / total_power)

    return {
        f"{prefix}__mean": mean_val,
        f"{prefix}__rms": rms,
        f"{prefix}__p2p": peak_to_peak,
        f"{prefix}__crest": crest_factor,
        f"{prefix}__impulse": impulse_factor,
        f"{prefix}__clearance": clearance_factor,
        f"{prefix}__kurtosis": kurt,
        f"{prefix}__skewness": skewness,
        f"{prefix}__spec_centroid": spectral_centroid,
        f"{prefix}__spec_entropy": spectral_entropy,
        f"{prefix}__dom_freq": dominant_freq,
        f"{prefix}__low_band": low_band_ratio,
        f"{prefix}__mid_band": mid_band_ratio,
        f"{prefix}__high_band": high_band_ratio,
    }


def extract_multichannel_features(
    channels: Mapping[str, np.ndarray],
    fs: float,
    metadata: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Extract DSP features across all sensor channels plus optional operating metadata."""
    feats: dict[str, float] = {}
    if metadata:
        for k, v in metadata.items():
            feats[str(k)] = float(v)
    for ch_name, arr in channels.items():
        feats.update(extract_channel_features(np.asarray(arr), fs=fs, prefix=ch_name))
    return feats


def compute_fft_spectrum(signal: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Return one-sided FFT frequency axis and amplitude spectrum for dashboard plotting."""
    x = np.asarray(signal, dtype=np.float64).ravel()
    x = x - np.mean(x)
    n = x.size
    window = np.hanning(n)
    fft_vals = np.fft.rfft(x * window)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    amps = (2.0 / n) * np.abs(fft_vals)
    return freqs, amps
