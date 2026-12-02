"""Tests for v2.0/v3.0 upgrades: sliding-window streaming, parity, edge ingestion, and bespoke SCADA console."""
from __future__ import annotations

import unittest

from precisionpulse.api.main import (
    SimulateScoreRequest,
    get_streaming_state,
    ingest_edge_packet,
    serve_console,
    simulate_and_score,
)
from precisionpulse.api.schemas import EdgeIngestRequest
from precisionpulse.data.simulator import simulate_bosch_cnc_waveforms
from precisionpulse.streaming.pipeline import (
    SlidingWindowFeatureStore,
    verify_online_offline_parity,
)


class TestV2EliteUpgrades(unittest.TestCase):
    def test_sliding_window_velocity_and_eviction(self) -> None:
        store = SlidingWindowFeatureStore(short_window_sec=60.0, long_window_sec=900.0)
        t0 = 1_700_000_000.0
        for i in range(5):
            store.push("CNC-TEST", rms_energy=0.5, peak_kurtosis=0.2, risk_score=0.1, is_critical=False, ts=t0 - 600 + i * 10)
        for i in range(3):
            store.push("CNC-TEST", rms_energy=2.0, peak_kurtosis=4.5, risk_score=0.85, is_critical=True, ts=t0 - 20 + i * 5)

        state = store.get_window_features("CNC-TEST", now=t0)
        self.assertEqual(state["events_1m"], 3)
        self.assertEqual(state["events_15m"], 8)
        self.assertGreater(state["rms_velocity_ratio"], 1.5)
        self.assertEqual(state["critical_rate_1m"], 1.0)
        self.assertGreater(state["risk_slope_per_min"], 0.0)

    def test_online_offline_feature_parity(self) -> None:
        waves = simulate_bosch_cnc_waveforms(anomalous=True, operation_id=7, n_samples=512)
        parity = verify_online_offline_parity(waves, fs=2000.0, metadata={"operation_id": 7.0})
        self.assertTrue(parity["parity_ok"])
        self.assertEqual(parity["mismatched_features"], [])
        self.assertLessEqual(parity["max_abs_diff"], 1e-9)

    def test_edge_ingest_endpoint_updates_stream_and_db(self) -> None:
        waves = simulate_bosch_cnc_waveforms(anomalous=True, operation_id=4, n_samples=256)
        req = EdgeIngestRequest(
            machine_id="CNC-EDGE-01",
            sampling_rate_hz=500.0,
            operation_id=4,
            channels={k: v.tolist() for k, v in waves.items()},
        )
        resp = ingest_edge_packet(req)
        self.assertEqual(resp.machine_id, "CNC-EDGE-01")
        self.assertGreaterEqual(resp.alert_id, 1)
        self.assertGreaterEqual(resp.streaming_window["events_1m"], 1)
        state = get_streaming_state("CNC-EDGE-01")
        self.assertGreaterEqual(state["events_1m"], 1)

    def test_bespoke_scada_console_and_simulate_endpoint(self) -> None:
        resp = serve_console()
        self.assertEqual(resp.status_code, 200)
        self.assertIn("PrecisionPulse PdM", resp.body.decode("utf-8"))

        sim = simulate_and_score(SimulateScoreRequest(machine_id="VMC-MATSUURA-01", wear_vb_mm=0.48, log_to_db=False))
        self.assertEqual(sim["machine_id"], "VMC-MATSUURA-01")
        self.assertTrue(sim["parity"]["parity_ok"])
        self.assertGreater(len(sim["waveform"]), 50)
        self.assertGreater(len(sim["fft_freqs"]), 20)


if __name__ == "__main__":
    unittest.main()
