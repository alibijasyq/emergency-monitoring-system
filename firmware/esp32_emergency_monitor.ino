/*
 * Emergency Monitoring System - ESP32 Edge Controller Firmware
 * Course: Programming on Internet of Things (IoT), IITU (3rd Year)
 * Team: Zhanabilov Alibi, Ismagambetov Tamerlan, Eruslanov Ersultan (IT3-2404CS)
 *
 * Hardware Mapping (Section 4.2, Figure 2):
 *   GPIO 34 (ADC1_6) -> Water Leakage Sensor (Analog, 0..100%)
 *   GPIO 35 (ADC1_7) -> MQ-2 Gas Sensor (Analog, ppm)
 *   GPIO 32 (ADC1_4) -> Photoelectric Smoke Sensor (Analog index 0..100% / digital flag)
 *   GPIO 26          -> Relay Module Channel 1 (12V Solenoid Shut-off Valve)
 *   GPIO 27          -> Relay Module Channel 2 (Piezo Buzzer / Alarm Siren)
 *   GPIO 14          -> Red Status LED (Warning blinking / Critical latched)
 *   GPIO 12          -> Green Status LED (Normal operation)
 */

#include <WiFi.h>
#include <PubSubClient.h>
#include <ArduinoJson.h>

// Wi-Fi & MQTT Broker Configuration
const char* WIFI_SSID     = "IITU_IoT_Lab";
const char* WIFI_PASSWORD = "********";
const char* MQTT_BROKER   = "broker.hivemq.com";
const int   MQTT_PORT     = 1883;
const char* DEVICE_ID     = "ESP32_EMERGENCY_01";

// MQTT Topics (Section 5)
const char* TOPIC_TELEMETRY = "emergency_system/device01/telemetry";
const char* TOPIC_ACTUATORS = "emergency_system/device01/actuators";
const char* TOPIC_STATUS    = "emergency_system/device01/status";

// Pin Definitions
constexpr int WATER_SENSOR_PIN = 34;
constexpr int GAS_SENSOR_PIN   = 35;
constexpr int SMOKE_SENSOR_PIN = 32;
constexpr int VALVE_RELAY_PIN  = 26;
constexpr int SIREN_RELAY_PIN  = 27;
constexpr int RED_LED_PIN      = 14;
constexpr int GREEN_LED_PIN    = 12;

// Threat Thresholds (Section 6.1, Table 2)
constexpr float WATER_WARN_PERC = 20.0f;
constexpr float WATER_CRIT_PERC = 60.0f;
constexpr float GAS_WARN_PPM    = 300.0f;
constexpr float GAS_CRIT_PPM    = 800.0f;
constexpr float SMOKE_WARN_PCT  = 20.0f;
constexpr float SMOKE_CRIT_PCT  = 50.0f;
constexpr float SMOKE_FLAG_PCT  = 35.0f;

// Adaptive Sampling Intervals (Section 5 & 6.2)
constexpr unsigned long NORMAL_INTERVAL_MS    = 1000;
constexpr unsigned long EMERGENCY_INTERVAL_MS = 200;

WiFiClient espClient;
PubSubClient mqttClient(espClient);

enum ThreatState { STATE_NORMAL = 0, STATE_WARNING = 1, STATE_CRITICAL = 2 };

unsigned long lastSampleMs = 0;
ThreatState currentState   = STATE_NORMAL;
bool criticalLatched       = false;
bool warnPrev              = false;
bool critPrev              = false;
bool redBlinkState         = false;

// Causal median-of-3 ring buffers (Section 6.2)
float waterBuf[3] = {0.0f, 0.0f, 0.0f};
float gasBuf[3]   = {100.0f, 100.0f, 100.0f};
float smokeBuf[3] = {0.0f, 0.0f, 0.0f};
int bufCount      = 0;

float lastValidWater = 0.0f;
float lastValidGas   = 100.0f;
float lastValidSmoke = 0.0f;

float median3(float a, float b, float c) {
  if (a > b) { float t = a; a = b; b = t; }
  if (b > c) { float t = b; b = c; c = t; }
  if (a > b) { float t = a; a = b; b = t; }
  return b;
}

float pushAndMedian(float* buf, int count, float val) {
  buf[0] = buf[1];
  buf[1] = buf[2];
  buf[2] = val;
  if (count == 1) return val;
  if (count == 2) return 0.5f * (buf[1] + buf[2]);
  return median3(buf[0], buf[1], buf[2]);
}

void applyOutputs(ThreatState state) {
  if (state == STATE_CRITICAL || criticalLatched) {
    digitalWrite(VALVE_RELAY_PIN, HIGH);   // Close solenoid valve
    digitalWrite(SIREN_RELAY_PIN, HIGH);   // Sound siren
    digitalWrite(RED_LED_PIN, HIGH);       // Latch Red LED ON
    digitalWrite(GREEN_LED_PIN, LOW);
  } else if (state == STATE_WARNING) {
    redBlinkState = !redBlinkState;
    digitalWrite(VALVE_RELAY_PIN, LOW);    // Valve open
    digitalWrite(SIREN_RELAY_PIN, LOW);    // Siren off
    digitalWrite(RED_LED_PIN, redBlinkState ? HIGH : LOW);
    digitalWrite(GREEN_LED_PIN, LOW);
  } else {
    digitalWrite(VALVE_RELAY_PIN, LOW);
    digitalWrite(SIREN_RELAY_PIN, LOW);
    digitalWrite(RED_LED_PIN, LOW);
    digitalWrite(GREEN_LED_PIN, HIGH);     // Green LED ON
  }
}

void mqttCallback(char* topic, byte* payload, unsigned int length) {
  StaticJsonDocument<256> doc;
  DeserializationError err = deserializeJson(doc, payload, length);
  if (err) {
    return;
  }

  if (String(topic) == TOPIC_ACTUATORS) {
    const char* waterValve = doc["water_valve"] | "";
    const char* gasValve   = doc["gas_valve"]   | "";
    const char* sirenCmd   = doc["siren_alarm"] | "";
    bool resetCmd          = doc["reset"]       | false;

    if (resetCmd) {
      criticalLatched = false;
      currentState    = STATE_NORMAL;
      applyOutputs(STATE_NORMAL);
      return;
    }

    bool shouldCloseValve = (strcmp(waterValve, "CLOSED") == 0) ||
                            (strcmp(gasValve, "CLOSED") == 0);
    bool shouldSoundSiren = (strcmp(sirenCmd, "ACTIVE") == 0);

    if (shouldCloseValve || shouldSoundSiren) {
      criticalLatched = true;
      currentState    = STATE_CRITICAL;
      applyOutputs(STATE_CRITICAL);
    }
  }
}

void ensureConnections() {
  if (WiFi.status() != WL_CONNECTED) {
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
    unsigned long startWait = millis();
    while (WiFi.status() != WL_CONNECTED && millis() - startWait < 3000) {
      delay(250);
    }
  }
  if (WiFi.status() == WL_CONNECTED && !mqttClient.connected()) {
    if (mqttClient.connect(DEVICE_ID)) {
      mqttClient.subscribe(TOPIC_ACTUATORS);
      mqttClient.publish(TOPIC_STATUS, "{\"device_id\":\"ESP32_EMERGENCY_01\",\"online\":true}");
    }
  }
}

float adcToWaterPercent(int rawAdc) {
  return constrain((rawAdc / 4095.0f) * 100.0f, 0.0f, 100.0f);
}

float adcToGasPpm(int rawAdc) {
  return constrain((rawAdc / 4095.0f) * 3000.0f, 0.0f, 3000.0f);
}

float adcToSmokePercent(int rawAdc) {
  return constrain((rawAdc / 4095.0f) * 100.0f, 0.0f, 100.0f);
}

void setup() {
  Serial.begin(115200);
  analogReadResolution(12); // 12-bit ADC: 0..4095

  pinMode(VALVE_RELAY_PIN, OUTPUT);
  pinMode(SIREN_RELAY_PIN, OUTPUT);
  pinMode(RED_LED_PIN, OUTPUT);
  pinMode(GREEN_LED_PIN, OUTPUT);

  applyOutputs(STATE_NORMAL);

  mqttClient.setServer(MQTT_BROKER, MQTT_PORT);
  mqttClient.setCallback(mqttCallback);
  ensureConnections();
}

void loop() {
  ensureConnections();
  if (mqttClient.connected()) {
    mqttClient.loop();
  }

  unsigned long now = millis();
  unsigned long interval = (currentState == STATE_NORMAL) ? NORMAL_INTERVAL_MS : EMERGENCY_INTERVAL_MS;

  if (now - lastSampleMs >= interval) {
    lastSampleMs = now;

    int waterRaw = analogRead(WATER_SENSOR_PIN);
    int gasRaw   = analogRead(GAS_SENSOR_PIN);
    int smokeRaw = analogRead(SMOKE_SENSOR_PIN);

    float waterSample = (waterRaw >= 0 && waterRaw <= 4095) ? adcToWaterPercent(waterRaw) : lastValidWater;
    float gasSample   = (gasRaw   >= 0 && gasRaw   <= 4095) ? adcToGasPpm(gasRaw)       : lastValidGas;
    float smokeSample = (smokeRaw >= 0 && smokeRaw <= 4095) ? adcToSmokePercent(smokeRaw) : lastValidSmoke;

    lastValidWater = waterSample;
    lastValidGas   = gasSample;
    lastValidSmoke = smokeSample;

    if (bufCount < 3) bufCount++;
    float waterPerc  = pushAndMedian(waterBuf, bufCount, waterSample);
    float gasPpm     = pushAndMedian(gasBuf, bufCount, gasSample);
    float smokeIndex = pushAndMedian(smokeBuf, bufCount, smokeSample);
    bool smokeDetected = (smokeIndex > SMOKE_FLAG_PCT);

    // Threshold checks + 2-sample confirmation (Section 6.2)
    bool warnRaw = (waterPerc > WATER_WARN_PERC) || (gasPpm > GAS_WARN_PPM) ||
                   (smokeIndex > SMOKE_WARN_PCT) || smokeDetected;
    bool critRaw = (waterPerc > WATER_CRIT_PERC) || (gasPpm > GAS_CRIT_PPM) ||
                   (smokeIndex > SMOKE_CRIT_PCT);

    bool warnConfirmed = warnRaw && warnPrev;
    bool critConfirmed = critRaw && critPrev;
    warnPrev = warnRaw;
    critPrev = critRaw;

    if (critConfirmed) {
      criticalLatched = true;
      currentState    = STATE_CRITICAL;
    } else if (criticalLatched) {
      currentState    = STATE_CRITICAL;
    } else if (warnConfirmed) {
      currentState    = STATE_WARNING;
    } else {
      currentState    = STATE_NORMAL;
    }

    applyOutputs(currentState);

    const char* statusStr = (currentState == STATE_CRITICAL) ? "CRITICAL_HAZARD" :
                            (currentState == STATE_WARNING)  ? "WARNING" : "NORMAL";

    StaticJsonDocument<256> payload;
    payload["device_id"]       = DEVICE_ID;
    payload["timestamp"]       = 1718000000UL + (now / 1000UL);
    payload["water_leak_perc"] = roundf(waterPerc * 100.0f) / 100.0f;
    payload["gas_ppm"]         = roundf(gasPpm * 10.0f) / 10.0f;
    payload["smoke_index"]     = roundf(smokeIndex * 100.0f) / 100.0f;
    payload["smoke_detected"]  = smokeDetected;
    payload["system_status"]   = statusStr;

    if (mqttClient.connected()) {
      char jsonBuffer[256];
      serializeJson(payload, jsonBuffer);
      mqttClient.publish(TOPIC_TELEMETRY, jsonBuffer);
    }
  }
}
