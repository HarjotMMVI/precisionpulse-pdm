# Edge Hardware Pilot Guide (ESP32 + MPU6050)

Turn PrecisionPulse PdM from a software portfolio project into a **real physical workshop pilot** for under ₹2,000.

## Bill of Materials
| Component | Approx. Cost (INR) | Purpose |
| :--- | :---: | :--- |
| ESP32 DevKit v1 (Wi-Fi) | ₹450 | 500 Hz sampling + HTTP/MQTT uplink |
| MPU6050 6-Axis Accelerometer | ₹180 | Tri-axial X/Y/Z vibration sensing (±8g) |
| Jumper wires + magnetic base / clamp | ₹250 | Non-invasive mounting on motor/spindle housing |
| 5V USB power adapter | ₹250 | Continuous shop-floor power |

## Wiring (I2C)
- `MPU6050 VCC` -> `ESP32 3V3`
- `MPU6050 GND` -> `ESP32 GND`
- `MPU6050 SDA` -> `ESP32 GPIO 21`
- `MPU6050 SCL` -> `ESP32 GPIO 22`

## Quick Test Without Hardware (`curl` / PowerShell)
You can simulate an ESP32 edge packet immediately against a running FastAPI server:
```powershell
Invoke-RestMethod -Uri "http://localhost:8000/v1/ingest/edge" -Method Post -ContentType "application/json" -Body '{
  "machine_id": "CNC-BOSCH-M01",
  "sampling_rate_hz": 500,
  "operation_id": 3,
  "channels": {
    "acc_x": [0.1, -0.2, 0.3, -0.1, 0.2, -0.3, 0.1, 0.0, 0.2, -0.1, 0.3, -0.2, 0.1, -0.1, 0.2, -0.2],
    "acc_y": [0.0, 0.1, -0.1, 0.2, -0.2, 0.1, 0.0, -0.1, 0.1, 0.2, -0.1, 0.0, 0.1, -0.2, 0.2, -0.1],
    "acc_z": [0.2, -0.3, 0.4, -0.2, 0.3, -0.4, 0.2, 0.1, 0.3, -0.2, 0.4, -0.3, 0.2, -0.1, 0.3, -0.3]
  }
}'
```
