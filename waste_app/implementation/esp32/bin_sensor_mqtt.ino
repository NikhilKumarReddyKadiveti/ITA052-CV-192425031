/*
 * Smart-bin fill sensor  (ESP32 + HC-SR04 ultrasonic) -> MQTT -> Streamlit dashboard
 *
 * Mount the sensor on the INSIDE of the lid, pointing down. It measures D = distance from the
 * lid to the top of the waste. The dashboard computes   fill % = (H - D) / H x 100.
 *
 * Wiring (HC-SR04 is a 5 V part; its ECHO pin MUST be reduced to 3.3 V for the ESP32,
 * e.g. a 1k + 2k resistor divider):
 *     HC-SR04 VCC -> 5V (VIN)     TRIG -> GPIO 5
 *     HC-SR04 GND -> GND          ECHO -> GPIO 18 (through the divider)
 *
 * Arduino IDE: install the "PubSubClient" library (Nick O'Leary). Board: "ESP32 Dev Module".
 * NOTE: written for the dashboard's payload format; compile and test on your own hardware.
 */
#include <WiFi.h>
#include <PubSubClient.h>

// ---------- edit these ----------
const char* WIFI_SSID   = "YOUR_WIFI";
const char* WIFI_PASS   = "YOUR_PASSWORD";
const char* MQTT_HOST   = "broker.hivemq.com";   // must match the "MQTT broker host" in the app
const int   MQTT_PORT   = 1883;
const char* BASE_TOPIC  = "capstone/wastebin";   // must match "Base topic" in the app (make it unique!)
const char* BIN_NAME    = "Canteen";             // one name per bin; new names appear automatically
const float BIN_HEIGHT  = 40.0;                  // cm, lid to the floor of the empty bin
const unsigned long PUBLISH_EVERY_MS = 2000;
// --------------------------------

const int TRIG_PIN = 5;
const int ECHO_PIN = 18;

WiFiClient net;
PubSubClient mqtt(net);
unsigned long lastPublish = 0;

// One ultrasonic ping. Returns distance in cm, or -1 when there was no echo.
float pingCm() {
  digitalWrite(TRIG_PIN, LOW);  delayMicroseconds(2);
  digitalWrite(TRIG_PIN, HIGH); delayMicroseconds(10);
  digitalWrite(TRIG_PIN, LOW);
  unsigned long us = pulseIn(ECHO_PIN, HIGH, 30000UL);   // 30 ms timeout (~5 m)
  if (us == 0) return -1;
  return us * 0.0343f / 2.0f;
}

// Median of 5 pings rejects the occasional spike from crumpled waste or a hand over the sensor.
float medianDistance() {
  float v[5]; int n = 0;
  for (int i = 0; i < 5; i++) {
    float d = pingCm();
    if (d > 0) v[n++] = d;
    delay(60);
  }
  if (n == 0) return -1;
  for (int i = 1; i < n; i++) {                           // insertion sort
    float k = v[i]; int j = i - 1;
    while (j >= 0 && v[j] > k) { v[j + 1] = v[j]; j--; }
    v[j + 1] = k;
  }
  return v[n / 2];
}

void connectWifi() {
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  while (WiFi.status() != WL_CONNECTED) delay(300);
}

void connectMqtt() {
  while (!mqtt.connected()) {
    String id = String("bin-") + BIN_NAME + "-" + String((uint32_t)ESP.getEfuseMac(), HEX);
    if (!mqtt.connect(id.c_str())) delay(2000);
  }
}

void setup() {
  pinMode(TRIG_PIN, OUTPUT);
  pinMode(ECHO_PIN, INPUT);
  Serial.begin(115200);
  connectWifi();
  mqtt.setServer(MQTT_HOST, MQTT_PORT);
}

void loop() {
  if (WiFi.status() != WL_CONNECTED) connectWifi();
  if (!mqtt.connected()) connectMqtt();
  mqtt.loop();

  if (millis() - lastPublish >= PUBLISH_EVERY_MS) {
    lastPublish = millis();
    float d = medianDistance();
    if (d > 0) {                                         // skip "no echo" readings
      char topic[96], payload[128];
      snprintf(topic, sizeof(topic), "%s/%s", BASE_TOPIC, BIN_NAME);
      snprintf(payload, sizeof(payload),
               "{\"bin\":\"%s\",\"distance_cm\":%.1f,\"height_cm\":%.1f}", BIN_NAME, d, BIN_HEIGHT);
      mqtt.publish(topic, payload);
      Serial.println(payload);
    }
  }
}
