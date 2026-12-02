"""Central configuration, paths, and precision-machinery fleet catalog."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT_DIR / "configs"
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
ARTIFACTS_DIR = Path(os.getenv("PRECISIONPULSE_ARTIFACTS_DIR", str(ROOT_DIR / "artifacts")))
DB_PATH = Path(os.getenv("PRECISIONPULSE_DB_PATH", str(ARTIFACTS_DIR / "telemetry.db")))

DEFAULT_FLEET: list[dict[str, Any]] = [
    {
        "machine_id": "VMC-MATSUURA-01",
        "name": "Matsuura MC-510V Vertical CNC (VMC)",
        "asset_class": "vmc_milling",
        "location": "Bay A - Precision Machining Cell",
        "sampling_rate_hz": 250,
        "channels": ["smcAC", "smcDC", "vib_table", "vib_spindle", "AE_table", "AE_spindle"],
        "wear_limit_vb_mm": 0.45,
        "dataset_source": "NASA / UC Berkeley Milling Wear (data.nasa.gov/dataset/milling-wear)",
        "economics": {
            "unplanned_downtime_cost_inr": 45000,
            "preventive_tool_swap_cost_inr": 3200,
        },
    },
    {
        "machine_id": "CNC-BOSCH-M01",
        "name": "Bosch 4-Axis Horizontal CNC (M01)",
        "asset_class": "cnc_4axis",
        "location": "Bay B - Production Line 1",
        "sampling_rate_hz": 2000,
        "channels": ["acc_x", "acc_y", "acc_z"],
        "operations": [f"OP{i:02d}" for i in range(15)],
        "dataset_source": "Bosch CNC Machining Dataset (UCI ID 752)",
        "economics": {
            "unplanned_downtime_cost_inr": 65000,
            "preventive_inspection_cost_inr": 4500,
        },
    },
    {
        "machine_id": "CNC-BOSCH-M02",
        "name": "Bosch 4-Axis Horizontal CNC (M02)",
        "asset_class": "cnc_4axis",
        "location": "Bay B - Production Line 2",
        "sampling_rate_hz": 2000,
        "channels": ["acc_x", "acc_y", "acc_z"],
        "dataset_source": "Bosch CNC Machining Dataset (UCI ID 752)",
        "economics": {
            "unplanned_downtime_cost_inr": 65000,
            "preventive_inspection_cost_inr": 4500,
        },
    },
    {
        "machine_id": "SPINDLE-GRIND-01",
        "name": "High-Speed Precision Grinder / Bearing Spindle",
        "asset_class": "rotating_spindle",
        "location": "Bay C - Surface Finishing & Cylindrical Grinding",
        "sampling_rate_hz": 12000,
        "channels": ["drive_end_acc", "fan_end_acc"],
        "dataset_source": "CWRU Bearing Data Center / Zero-Label Unsupervised Mode",
        "economics": {
            "unplanned_downtime_cost_inr": 52000,
            "preventive_bearing_swap_cost_inr": 5800,
        },
    },
]


def load_fleet_config() -> list[dict[str, Any]]:
    """Load fleet config from configs/machines.yaml if PyYAML is installed, else fallback."""
    yaml_path = CONFIG_DIR / "machines.yaml"
    if yaml_path.exists():
        try:
            import yaml

            parsed = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict) and "fleet" in parsed:
                return parsed["fleet"]
        except Exception:
            pass
    return DEFAULT_FLEET


def get_machine_spec(machine_id: str) -> dict[str, Any]:
    for item in load_fleet_config():
        if item["machine_id"] == machine_id:
            return item
    raise KeyError(f"Unknown machine_id: {machine_id}")
