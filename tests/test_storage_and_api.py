"""Unit & integration tests for SQLite alert store, waveform simulator, and FastAPI endpoints."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from precisionpulse.data.simulator import (
    simulate_bosch_cnc_waveforms,
    simulate_spindle_bearing_waveforms,
    simulate_vmc_cut_waveforms,
)
from precisionpulse.models.inference import PrecisionPulseInference
from precisionpulse.storage.db import TelemetryStore


class TestStorageAndInference(unittest.TestCase):
    def test_sqlite_store_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TelemetryStore(Path(tmp) / "test.db")
            eid = store.log_event(
                machine_id="VMC-MATSUURA-01",
                asset_class="vmc_milling",
                severity="WARNING",
                score=0.39,
                summary="Test wear warning",
                details={"vb_mm": 0.39},
            )
            self.assertGreaterEqual(eid, 1)
            events = store.list_events(machine_id="VMC-MATSUURA-01", limit=10)
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]["details"]["vb_mm"], 0.39)

    def test_multimachine_inference_fallback_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            eng = PrecisionPulseInference(artifacts_dir=tmp)
            vmc_res = eng.predict_vmc_wear(simulate_vmc_cut_waveforms(wear_vb_mm=0.35))
            self.assertIn("predicted_flank_wear_vb_mm", vmc_res)
            cnc_res = eng.predict_cnc_anomaly(simulate_bosch_cnc_waveforms(anomalous=True))
            self.assertIn("anomaly_probability", cnc_res)
            sp_res = eng.predict_spindle_unsupervised(simulate_spindle_bearing_waveforms(faulty=True))
            self.assertIn("anomaly_score", sp_res)

    def test_fastapi_routes_registered(self) -> None:
        from precisionpulse.api.main import app, health, list_fleet

        h = health()
        self.assertEqual(h.status, "ok")
        self.assertGreaterEqual(h.fleet_count, 3)
        fleet = list_fleet()
        self.assertEqual(len(fleet["fleet"]), h.fleet_count)
        paths = {route.path for route in app.routes}
        self.assertIn("/v1/predict/vmc-wear", paths)
        self.assertIn("/v1/predict/cnc-anomaly", paths)
        self.assertIn("/v1/predict/unsupervised", paths)
        self.assertIn("/ws/telemetry/{machine_id}", paths)


if __name__ == "__main__":
    unittest.main()
