"""Unit tests for time- and frequency-domain DSP feature extraction."""
from __future__ import annotations

import unittest

import numpy as np

from precisionpulse.features.dsp import (
    compute_fft_spectrum,
    extract_channel_features,
    extract_multichannel_features,
)


class TestDSPFeatures(unittest.TestCase):
    def test_sine_wave_dominant_frequency(self) -> None:
        fs = 1000.0
        t = np.arange(2048) / fs
        sig = 2.0 * np.sin(2.0 * np.pi * 125.0 * t)
        feats = extract_channel_features(sig, fs=fs, prefix="acc_x")
        self.assertAlmostEqual(feats["acc_x__dom_freq"], 125.0, delta=5.0)
        self.assertGreater(feats["acc_x__rms"], 1.3)
        self.assertAlmostEqual(
            feats["acc_x__low_band"] + feats["acc_x__mid_band"] + feats["acc_x__high_band"],
            1.0,
            places=4,
        )

    def test_multichannel_and_fft(self) -> None:
        fs = 250.0
        t = np.arange(512) / fs
        waves = {"vib_spindle": np.sin(2 * np.pi * 40 * t), "smcAC": np.cos(2 * np.pi * 50 * t)}
        feats = extract_multichannel_features(waves, fs=fs, metadata={"DOC_mm": 1.5})
        self.assertIn("DOC_mm", feats)
        self.assertIn("vib_spindle__kurtosis", feats)
        self.assertIn("smcAC__spec_entropy", feats)
        freqs, amps = compute_fft_spectrum(waves["vib_spindle"], fs=fs)
        self.assertEqual(len(freqs), len(amps))
        self.assertAlmostEqual(float(freqs[int(np.argmax(amps))]), 40.0, delta=1.5)


if __name__ == "__main__":
    unittest.main()
