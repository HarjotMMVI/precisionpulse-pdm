"""MQTT-to-FastAPI edge telemetry bridge for shop-floor ESP32/Raspberry Pi vibration nodes.

Subscribes to MQTT topic `precisionpulse/+/vibration` and forwards JSON waveform payloads
to the PrecisionPulse FastAPI endpoint `POST /v1/ingest/edge`.

Usage:
    pip install paho-mqtt requests
    python edge/mqtt_ingestor.py --broker localhost --port 1883 --api http://localhost:8000
"""
from __future__ import annotations

import argparse
import json
import logging

import requests

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("mqtt_ingestor")


def run_bridge(broker: str, port: int, topic: str, api_url: str) -> None:
    try:
        import paho.mqtt.client as mqtt
    except ImportError as exc:
        raise SystemExit("Install paho-mqtt first: pip install paho-mqtt") from exc

    endpoint = f"{api_url.rstrip('/')}/v1/ingest/edge"

    def on_connect(client, userdata, flags, rc):
        log.info("Connected to MQTT broker %s:%d (rc=%s), subscribing to %s", broker, port, rc, topic)
        client.subscribe(topic)

    def on_message(client, userdata, msg):
        try:
            payload = json.loads(msg.payload.decode("utf-8"))
            resp = requests.post(endpoint, json=payload, timeout=5)
            resp.raise_for_status()
            data = resp.json()
            log.info(
                "Machine=%s | Severity=%s | AlertID=%s | 1m-RMS=%.4f",
                data["machine_id"],
                data["result"]["severity"],
                data["alert_id"],
                data["streaming_window"]["rms_mean_1m"],
            )
        except Exception as exc:
            log.error("Failed to process MQTT packet on %s: %s", msg.topic, exc)

    client = mqtt.Client()
    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(broker, port, keepalive=60)
    client.loop_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description="PrecisionPulse MQTT Edge Ingestor")
    parser.add_argument("--broker", default="localhost")
    parser.add_argument("--port", type=int, default=1883)
    parser.add_argument("--topic", default="precisionpulse/+/vibration")
    parser.add_argument("--api", default="http://localhost:8000")
    args = parser.parse_args()
    run_bridge(args.broker, args.port, args.topic, args.api)


if __name__ == "__main__":
    main()
