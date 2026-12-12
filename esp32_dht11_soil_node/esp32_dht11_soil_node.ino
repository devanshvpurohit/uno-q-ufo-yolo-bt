// SPDX-License-Identifier: MIT
// UNO Q Rover — ESP32 Bluetooth BLE Only Environment & Soil Node (DHT11 + HW-103)
//
// Communicates strictly over Bluetooth Low Energy (BLE) — ZERO Wi-Fi!
// Keeps all Wi-Fi slots on the RC UFO AP free and coexists cleanly with UNO Q HC-05.
// Transports:
//   1. BLE Manufacturer Data Beacon (Company ID 0x4553) auto-decoded by UNO Q car_host_agent.py
//   2. BLE GATT Read Characteristic (Service 45530001-..., Char 45530002-...) for JSON inspection
//   3. USB Serial JSON line (115200 baud) for local bench calibration (`CAL_DRY`, `CAL_WET`, `STATUS`)
//
// ===================== EXACT WIRING (3.3V LOGIC ONLY) =====================
//   DHT11 Module (3-pin PCB with onboard pull-up; add 10k to 3.3V if bare 4-pin):
//     VCC  -> 3.3V
//     GND  -> GND
//     DATA -> GPIO 4
//
//   HW-103 Soil Moisture Sensor (IMPORTANT: power VCC from 3.3V, NEVER 5V!):
//     VCC  -> 3.3V   (5V can exceed ESP32's 3.3V ADC limit on AO!)
//     GND  -> GND
//     AO   -> GPIO 34 (ADC1_CH6)
//     DO   -> Not required (set SOIL_DO_PIN = 32 below only if wired)
//
//   Optional Push Button:
//     One leg -> GPIO 27 (INPUT_PULLUP), other leg -> GND
//
// Required Library (Arduino IDE Library Manager):
//   - "DHT sensor library" by Adafruit (+ "Adafruit Unified Sensor")

#include <Arduino.h>
#include <BLEAdvertising.h>
#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLEUtils.h>
#include <DHT.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ===================== USER CONFIGURATION =====================
static const char *NODE_ID = "esp32-env-1";

// BLE GATT Service & Characteristic UUIDs for optional direct phone/BLE-client reads
static const char *BLE_SVC_UUID = "45530001-0000-1000-8000-00805f9b34fb";
static const char *BLE_CHR_UUID = "45530002-0000-1000-8000-00805f9b34fb";

// Hardware GPIO pins
#define DHT_PIN           4
#define DHT_TYPE          DHT11
#define SOIL_AO_PIN       34   // ADC1 input-only pin
#define SOIL_DO_PIN       -1   // Set to 32 if wiring HW-103 DO comparator pin
#define SOIL_PWR_PIN      -1   // Optional GPIO probe power (-1 if wired to 3.3V)
#define MSG_BTN_PIN       27   // Optional push button -> GND (INPUT_PULLUP)
#define STATUS_LED_PIN    2    // Built-in blue LED on most ESP32 DevKit boards

// Soil ADC calibration (12-bit 0..4095, inverted: higher voltage = drier soil)
static int SOIL_DRY_RAW = 3850;
static int SOIL_WET_RAW = 1400;
static const int SOIL_DRY_ALERT_PCT = 30;

// Timing intervals (DHT11 requires >= 2000ms between physical reads)
static const uint32_t DHT_INTERVAL_MS  = 2500;
static const uint32_t SOIL_INTERVAL_MS = 500;
static const uint32_t TX_INTERVAL_MS   = 1200;
// ==============================================================

DHT dht(DHT_PIN, DHT_TYPE);
static BLEAdvertising *pAdv = nullptr;
static BLECharacteristic *pJsonChar = nullptr;

struct SensorState {
  float tempC = 0.0f;
  float humPct = 0.0f;
  float heatIndexC = 0.0f;
  bool dhtOk = false;
  uint8_t dhtFailStreak = 0;

  int soilRaw = 0;
  int soilPct = 0;
  bool soilDry = false;
  int soilDoRaw = -1;
  uint8_t seq = 0;
  uint8_t msgBtnCount = 0;
};

static SensorState gState;
static bool gMsgBtnStable = false;
static bool gMsgBtnLastRaw = false;
static uint32_t gMsgBtnChangeMs = 0;
static uint32_t gLastDhtMs = 0;
static uint32_t gLastSoilMs = 0;
static uint32_t gLastTxMs = 0;
static char gJsonBuf[320];

static const char *soilLabel(int pct) {
  if (pct <= SOIL_DRY_ALERT_PCT) return "DRY";
  if (pct >= 75) return "WET";
  return "MOIST";
}

static int readSoilAveragedRaw() {
  if (SOIL_PWR_PIN >= 0) {
    digitalWrite(SOIL_PWR_PIN, HIGH);
    delay(12);
  }
  const int SAMPLES = 16;
  int sum = 0;
  int minV = 4095;
  int maxV = 0;
  for (int i = 0; i < SAMPLES; ++i) {
    int v = analogRead(SOIL_AO_PIN);
    sum += v;
    if (v < minV) minV = v;
    if (v > maxV) maxV = v;
    delay(2);
  }
  if (SOIL_PWR_PIN >= 0) {
    digitalWrite(SOIL_PWR_PIN, LOW);
  }
  return (sum - minV - maxV) / (SAMPLES - 2);
}

static int computeSoilPercent(int rawVal) {
  int span = SOIL_DRY_RAW - SOIL_WET_RAW;
  if (abs(span) < 50) span = 1;
  long pct = (long)(SOIL_DRY_RAW - rawVal) * 100L / (long)span;
  if (pct < 0) pct = 0;
  if (pct > 100) pct = 100;
  return (int)pct;
}

static void sampleSensors(uint32_t nowMs) {
  if (nowMs - gLastSoilMs >= SOIL_INTERVAL_MS || gLastSoilMs == 0) {
    gLastSoilMs = nowMs;
    gState.soilRaw = readSoilAveragedRaw();
    gState.soilPct = computeSoilPercent(gState.soilRaw);
    if (SOIL_DO_PIN >= 0) {
      gState.soilDoRaw = digitalRead(SOIL_DO_PIN);
      gState.soilDry = (gState.soilDoRaw == HIGH) || (gState.soilPct <= SOIL_DRY_ALERT_PCT);
    } else {
      gState.soilDoRaw = -1;
      gState.soilDry = (gState.soilPct <= SOIL_DRY_ALERT_PCT);
    }
  }

  if ((gLastDhtMs == 0 && nowMs >= 1200) || (gLastDhtMs != 0 && nowMs - gLastDhtMs >= DHT_INTERVAL_MS)) {
    gLastDhtMs = nowMs;
    float h = dht.readHumidity();
    float t = dht.readTemperature(false);
    if (!isnan(t) && !isnan(h) && t > -20.0f && t < 75.0f && h >= 0.0f && h <= 100.0f) {
      gState.tempC = t;
      gState.humPct = h;
      gState.heatIndexC = dht.computeHeatIndex(t, h, false);
      gState.dhtOk = true;
      gState.dhtFailStreak = 0;
    } else {
      if (gState.dhtFailStreak < 255) gState.dhtFailStreak++;
      if (gState.dhtFailStreak >= 3) {
        gState.dhtOk = false;
      }
    }
  }
}

static void buildTelemetryJson() {
  snprintf(
      gJsonBuf, sizeof(gJsonBuf),
      "{\"src\":\"esp32_env\",\"node\":\"%s\",\"transport\":\"ble\","
      "\"temp_c\":%.1f,\"hum\":%.1f,\"heat_index_c\":%.1f,"
      "\"soil_raw\":%d,\"soil_pct\":%d,\"soil_dry\":%s,\"soil_state\":\"%s\","
      "\"soil_do\":%d,\"dht_ok\":%s,\"ip\":\"ble\",\"seq\":%u,\"btn_msg\":%u,\"uptime_s\":%lu}",
      NODE_ID,
      gState.dhtOk ? gState.tempC : 0.0f,
      gState.dhtOk ? gState.humPct : 0.0f,
      gState.dhtOk ? gState.heatIndexC : 0.0f,
      gState.soilRaw,
      gState.soilPct,
      gState.soilDry ? "true" : "false",
      soilLabel(gState.soilPct),
      gState.soilDoRaw,
      gState.dhtOk ? "true" : "false",
      (unsigned)gState.seq,
      (unsigned)gState.msgBtnCount,
      (unsigned long)(millis() / 1000UL));
}

static void updateBleTelemetry() {
  if (pJsonChar) {
    pJsonChar->setValue((uint8_t *)gJsonBuf, strlen(gJsonBuf));
  }
  if (!pAdv) return;

  // Compact 12-byte BLE Manufacturer Data frame for UNO Q car_host_agent.py (0x4553)
  uint8_t mfg[12];
  mfg[0] = 0x53; // Company ID LSB ('E','S' -> 0x4553)
  mfg[1] = 0x45; // Company ID MSB
  mfg[2] = 0xA1; // UNO Q ESP32 sensor magic
  mfg[3] = (gState.dhtOk ? 0x01 : 0x00) | (gState.soilDry ? 0x02 : 0x00) | ((gState.msgBtnCount & 0x07) << 2);

  int16_t t10 = gState.dhtOk ? (int16_t)lroundf(gState.tempC * 10.0f) : (int16_t)-32768;
  uint16_t h10 = gState.dhtOk ? (uint16_t)lroundf(gState.humPct * 10.0f) : (uint16_t)0xFFFF;
  uint16_t raw = (uint16_t)constrain(gState.soilRaw, 0, 4095);

  mfg[4] = (uint8_t)(t10 & 0xFF);
  mfg[5] = (uint8_t)((t10 >> 8) & 0xFF);
  mfg[6] = (uint8_t)(h10 & 0xFF);
  mfg[7] = (uint8_t)((h10 >> 8) & 0xFF);
  mfg[8] = (uint8_t)constrain(gState.soilPct, 0, 100);
  mfg[9] = (uint8_t)(raw & 0xFF);
  mfg[10] = (uint8_t)((raw >> 8) & 0xFF);
  mfg[11] = gState.seq;

  BLEAdvertisementData advData;
  advData.setFlags(0x06); // BR/EDR not supported + General Discoverable
#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
  String mfgStr;
  mfgStr.reserve(sizeof(mfg));
  mfgStr.concat((const char *)mfg, (unsigned int)sizeof(mfg));
  advData.setManufacturerData(mfgStr);
#else
  std::string mfgStr((const char *)mfg, sizeof(mfg));
  advData.setManufacturerData(mfgStr);
#endif

  BLEAdvertisementData scanData;
  scanData.setName(NODE_ID);

  pAdv->stop();
  pAdv->setAdvertisementData(advData);
  pAdv->setScanResponseData(scanData);
  pAdv->start();
}

static void handleSerialCommands() {
  if (!Serial.available()) return;
  String line = Serial.readStringUntil('\n');
  line.trim();
  if (line == "CAL_DRY") {
    SOIL_DRY_RAW = readSoilAveragedRaw();
    Serial.printf("{\"cal\":\"dry\",\"soil_dry_raw\":%d}\n", SOIL_DRY_RAW);
  } else if (line == "CAL_WET") {
    SOIL_WET_RAW = readSoilAveragedRaw();
    Serial.printf("{\"cal\":\"wet\",\"soil_wet_raw\":%d}\n", SOIL_WET_RAW);
  } else if (line == "STATUS") {
    buildTelemetryJson();
    Serial.println(gJsonBuf);
  }
}

void setup() {
  Serial.begin(115200);
  delay(200);

  if (STATUS_LED_PIN >= 0) {
    pinMode(STATUS_LED_PIN, OUTPUT);
    digitalWrite(STATUS_LED_PIN, LOW);
  }
  if (SOIL_PWR_PIN >= 0) {
    pinMode(SOIL_PWR_PIN, OUTPUT);
    digitalWrite(SOIL_PWR_PIN, LOW);
  }
  if (SOIL_DO_PIN >= 0) {
    pinMode(SOIL_DO_PIN, INPUT_PULLUP);
  }
  if (MSG_BTN_PIN >= 0) {
    pinMode(MSG_BTN_PIN, INPUT_PULLUP);
  }

  analogReadResolution(12);
  analogSetPinAttenuation(SOIL_AO_PIN, ADC_11db);
  dht.begin();

  BLEDevice::init(NODE_ID);
  BLEServer *pServer = BLEDevice::createServer();
  BLEService *pService = pServer->createService(BLE_SVC_UUID);
  pJsonChar = pService->createCharacteristic(
      BLE_CHR_UUID,
      BLECharacteristic::PROPERTY_READ);
  pJsonChar->setValue("{\"status\":\"booting\"}");
  pService->start();

  pAdv = BLEDevice::getAdvertising();
  pAdv->addServiceUUID(BLE_SVC_UUID);
  pAdv->start();

  Serial.println("{\"status\":\"esp32_ble_ready\",\"node\":\"" + String(NODE_ID) + "\"}");
}

void loop() {
  uint32_t nowMs = millis();

  sampleSensors(nowMs);
  handleSerialCommands();

  if (MSG_BTN_PIN >= 0) {
    bool rawBtn = (digitalRead(MSG_BTN_PIN) == LOW);
    if (rawBtn != gMsgBtnLastRaw) {
      gMsgBtnLastRaw = rawBtn;
      gMsgBtnChangeMs = nowMs;
    }
    if ((nowMs - gMsgBtnChangeMs) >= 45UL && rawBtn != gMsgBtnStable) {
      gMsgBtnStable = rawBtn;
      if (gMsgBtnStable) {
        gState.msgBtnCount++;
        gLastTxMs = nowMs - TX_INTERVAL_MS; // Broadcast immediately over BLE
      }
    }
  }

  if (nowMs - gLastTxMs >= TX_INTERVAL_MS) {
    gLastTxMs = nowMs;
    gState.seq++;
    buildTelemetryJson();
    Serial.println(gJsonBuf);
    updateBleTelemetry();
    if (STATUS_LED_PIN >= 0) {
      digitalWrite(STATUS_LED_PIN, !digitalRead(STATUS_LED_PIN));
    }
  }

  delay(20);
}
