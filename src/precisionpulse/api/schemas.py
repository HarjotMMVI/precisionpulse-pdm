"""Pydantic request and response schemas for the PrecisionPulse PdM FastAPI service."""
from __future__ import annotations

from typing import Any, Dict, List

from pydantic import BaseModel, Field


class VmcPredictRequest(BaseModel):
    machine_id: str = Field(default="VMC-MATSUURA-01")
    doc_mm: float = Field(default=1.5, gt=0.0)
    feed_mm_rev: float = Field(default=0.5, gt=0.0)
    material_code: int = Field(default=1, ge=1, le=2, description="1=Cast Iron, 2=Steel")
    sampling_rate_hz: float = Field(default=250.0, gt=0.0)
    channels: Dict[str, List[float]]


class CncAnomalyRequest(BaseModel):
    machine_id: str = Field(default="CNC-BOSCH-M01")
    operation_id: int = Field(default=3, ge=0, le=14)
    sampling_rate_hz: float = Field(default=2000.0, gt=0.0)
    channels: Dict[str, List[float]]


class SpindleUnsupervisedRequest(BaseModel):
    machine_id: str = Field(default="SPINDLE-GRIND-01")
    sampling_rate_hz: float = Field(default=12000.0, gt=0.0)
    channels: Dict[str, List[float]]


class EdgeIngestRequest(BaseModel):
    """Unified payload sent by ESP32+MPU6050 firmware or MQTT bridge."""

    machine_id: str = Field(default="CNC-BOSCH-M01")
    sampling_rate_hz: float = Field(default=500.0, gt=0.0)
    operation_id: int = Field(default=3, ge=0, le=14)
    channels: Dict[str, List[float]]


class DriftCheckRequest(BaseModel):
    asset_class: str = Field(default="vmc_milling")
    current_records: List[Dict[str, float]]


class HealthResponse(BaseModel):
    status: str
    version: str
    fleet_count: int
    artifacts_ready: Dict[str, bool]


class GenericPredictionResponse(BaseModel):
    machine_id: str
    asset_class: str
    alert_id: int
    result: Dict[str, Any]


class EdgeIngestResponse(BaseModel):
    machine_id: str
    asset_class: str
    alert_id: int
    result: Dict[str, Any]
    streaming_window: Dict[str, Any]
