/*
 * PrecisionPulse PdM — ESP32 + MPU6050 Industrial Vibration Edge Node
 *
 * Hardware BOM (~INR 1,500–2,000 total):
 *   - ESP32 DevKit v1 (Wi-Fi + dual-core 240 MHz)
 *   - MPU6050 6-axis IMU / Accelerometer (I2C: SDA=GPIO21, SCL=GPIO22, VCC=3.3V, GND=GND)
 *   - Magnetic base / epoxy mount attached to CNC spindle housing or motor bearing end-bell
 *
 * Streams 256-sample tri-axial (acc_x, acc_y, acc_z) windows at ~500 Hz over HTTP POST
 * directly to PrecisionPulse FastAPI endpoint: POST /v1/ingest/edge
 */

#include <WiFi.h>
#include <HTTPClient.h>
#include <Wire.h>

const char* WIFI_SSID     = "YOUR_FACTORY_WIFI";
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";
const char* API_ENDPOINT  = "http://192.168.1.50:8000/v1/ingest/edge";
const char* MACHINE_ID    = "CNC-BOSCH-M01";

const uint8_t MPU_ADDR    = 0x68;
const int SAMPLE_COUNT    = 256;
const int SAMPLE_RATE_HZ  = 500;
const int SAMPLE_DELAY_US = 1000000 / SAMPLE_RATE_HZ;

float accX[SAMPLE_COUNT];
float accY[SAMPLE_COUNT];
float accZ[SAMPLE_COUNT];

void initMPU6050() {
  Wire.begin(21, 22);
  Wire.setClock(400000);  // 400 kHz Fast-Mode I2C
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x6B);       // PWR_MGMT_1 register
  Wire.write(0x00);       // Wake up MPU6050
  Wire.endTransmission(true);

  // Set accelerometer range to +/- 8g (register 0x1C -> 0x10)
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x1C);
  Wire.write(0x10);
  Wire.endTransmission(true);
}

void readAccelSample(float &ax, float &ay, float &az) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);  // ACCEL_XOUT_H
  Wire.endTransmission(false);
  Wire.requestFrom(MPU_ADDR, (uint8_t)6, true);

  int16_t rawX = (Wire.read() << 8) | Wire.read();
  int16_t rawY = (Wire.read() << 8) | Wire.read();
  int16_t rawZ = (Wire.read() << 8) | Wire.read();

  // +/- 8g sensitivity = 4096 LSB/g
  ax = rawX / 4096.0f;
  ay = rawY / 4096.0f;
  az = rawZ / 4096.0f;
}

String formatArray(const float* arr, int n) {
  String s = "[";
  for (int i = 0; i < n; i++) {
    s += String(arr[i], 4);
    if (i < n - 1) s += ",";
  }
  s += "]";
  return s;
}

void setup() {
  Serial.begin(115200);
  initMPU6050();

  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.print("Connecting to Wi-Fi");
  while (WiFi.status() != WL_CONNECTED) {
    delay(400);
    Serial.print(".");
  }
  Serial.println("\nConnected! Streaming vibration windows to PrecisionPulse PdM...");
}

void loop() {
  // 1. Capture high-frequency window
  for (int i = 0; i < SAMPLE_COUNT; i++) {
    unsigned long tStart = micros();
    readAccelSample(accX[i], accY[i], accZ[i]);
    while (micros() - tStart < (unsigned long)SAMPLE_DELAY_US) {
      // tight timing loop for uniform sampling interval
    }
  }

  // 2. Build JSON payload & POST to FastAPI /v1/ingest/edge
  if (WiFi.status() == WL_CONNECTED) {
    HTTPClient http;
    http.begin(API_ENDPOINT);
    http.addHeader("Content-Type", "application/json");

    String payload = "{\"machine_id\":\"" + String(MACHINE_ID) +
                     "\",\"sampling_rate_hz\":" + String(SAMPLE_RATE_HZ) +
                     ",\"operation_id\":3,\"channels\":{\"acc_x\":" + formatArray(accX, SAMPLE_COUNT) +
                     ",\"acc_y\":" + formatArray(accY, SAMPLE_COUNT) +
                     ",\"acc_z\":" + formatArray(accZ, SAMPLE_COUNT) + "}}";

    int code = http.POST(payload);
    Serial.printf("POST /v1/ingest/edge -> HTTP %d\n", code);
    if (code > 0) {
      Serial.println(http.getString());
    }
    http.end();
  }

  delay(1000);
}
