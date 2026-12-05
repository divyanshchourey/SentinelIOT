// Arduino IDE: install "ESP32" board support and the PubSubClient library.
#include <WiFi.h>
#include <PubSubClient.h>

const char* SSID = "YOUR_WIFI";
const char* PASS = "YOUR_PASS";
const char* BROKER = "192.168.1.50";   // laptop LAN IP
const char* DEVICE_ID = "esp32_01";
unsigned long PUBLISH_MS = 5000;       // set to 500 for the anomaly demo, then re-flash

WiFiClient wifi; PubSubClient mqtt(wifi);
unsigned long last = 0; int seq = 0;

void connectAll() {
  while (WiFi.status() != WL_CONNECTED) { WiFi.begin(SSID, PASS); delay(2000); }
  while (!mqtt.connected()) { if (!mqtt.connect(DEVICE_ID)) delay(2000); }
}

void setup() { Serial.begin(115200); mqtt.setServer(BROKER, 1883); connectAll(); }

void loop() {
  if (!mqtt.connected() || WiFi.status() != WL_CONNECTED) connectAll();
  mqtt.loop();
  if (millis() - last >= PUBLISH_MS) {
    last = millis();
    float t = 28.0 + random(-10, 10) / 10.0, h = 60.0 + random(-30, 30) / 10.0;
    char msg[128];
    snprintf(msg, sizeof(msg),
      "{\"device_id\":\"%s\",\"temperature\":%.1f,\"humidity\":%.1f,\"seq\":%d}", DEVICE_ID, t, h, seq++);
    mqtt.publish("lab/esp32_01/telemetry", msg);
  }
}
