// Project: VigilPulse - Smart Elderly Health Band (OLED + TinyML Fall + BLE + Firebase RTDB)
#include <Arduino.h>
#include <Wire.h>
#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <HTTPClient.h>
#include <algorithm>
#include <initializer_list>
#include <U8g2lib.h>
#include <OneWire.h>
#include <DallasTemperature.h>
#include <DHT.h>
#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLEUtils.h>
#include <BLE2902.h>
#include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "MAX30105.h"
#include "BuzzerMelody.h"
#include "model.h"

// ---------------------- CONFIG & PINS ------------------------------
#define WIFI_SSID           "YOUR_WIFI_SSID"
#define WIFI_PASSWORD       "YOUR_WIFI_PASSWORD"
#define FIREBASE_DB_URL     "https://your-project-id-default-rtdb.firebaseio.com"
#define FIREBASE_AUTH_TOKEN "" // Leave "" for open test rules

#define SDA_PIN 21
#define SCL_PIN 22
#define MPU_ADDR 0x68
#define ONE_WIRE_BUS 4
#define DHT_PIN 19
#define BUZZER_PIN 25
#define CANCEL_BTN_PIN 18
#define ONBOARD_BOOT_PIN 0

#define BLE_DEVICE_NAME            "ESP32 Smart Band"
#define BLE_SERVICE_UUID           "6e400001-b5a3-f393-e0a9-e50e24dcca9e"
#define BLE_CHARACTERISTIC_UUID_RX "6e400002-b5a3-f393-e0a9-e50e24dcca9e"
#define BLE_CHARACTERISTIC_UUID_TX "6e400003-b5a3-f393-e0a9-e50e24dcca9e"

// ---------------------- HARDWARE INSTANCES -------------------------
U8G2_SH1106_128X64_NONAME_F_HW_I2C u8g2(U8G2_R0, U8X8_PIN_NONE);
NonBlockingAudioEngine bandAudio;
MAX30105 particleSensor;
OneWire oneWire(ONE_WIRE_BUS);
DallasTemperature tempSensor(&oneWire);
DHT dht(DHT_PIN, DHT11);

// ---------------------- TINYML & FALL CONSTANTS --------------------
constexpr unsigned long SAMPLE_INTERVAL_US = 20000; // 50 Hz
constexpr unsigned long FALL_COUNTDOWN_MS  = 10000;
constexpr unsigned long COOLDOWN_MS        = 6000;
constexpr unsigned long CANCEL_DISPLAY_MS  = 1500;
constexpr unsigned long FALL_REFRACTORY_MS = 25000;
constexpr unsigned long FIREBASE_SYNC_MS   = 3000;
constexpr float FALL_THRESHOLD             = 0.82f;
constexpr float MIN_FALL_IMPACT_G          = 2.40f;
constexpr int WINDOW_SIZE                  = MODEL_INPUT_WINDOW_SIZE;
constexpr int NUM_CHANNELS                 = MODEL_INPUT_CHANNELS;
constexpr int TENSOR_ARENA_SIZE            = 60 * 1024;

alignas(16) uint8_t tensor_arena[TENSOR_ARENA_SIZE];
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor *input_tensor = nullptr, *output_tensor = nullptr;

float sampleWindow[WINDOW_SIZE][NUM_CHANNELS];
int bufferHead = 0, totalSampled = 0;
unsigned long lastSampleTimeUs = 0;
float gx_offset = 0, gy_offset = 0, gz_offset = 0, accel_scale_trim = 1.0f;

// ---------------------- STATE & TELEMETRY --------------------------
enum WatchMode { WATCH_FACE, WATCH_COUNTDOWN, WATCH_SIREN, WATCH_CANCELLED };
WatchMode watchMode = WATCH_FACE;

unsigned long fallCountdownStart = 0, fallConfirmedStart = 0, fallCancelledStart = 0, fallRefractoryUntil = 0;
float pendingFallImpactG = 0.0f;

bool wristContact = false, envDataValid = false, tempFound = false, tempPending = false;
int32_t liveHR = 0, liveSpO2 = 0;
float liveBodyTemp = -127.0f, liveEnvTemp = 0.0f, liveEnvHum = 0.0f, liveAccelG = 1.0f;
const char* liveMotionState = "REST";
int liveBatteryPct = 100;

unsigned long lastTempReqMs = 0, lastDhtMs = 0, lastOledMs = 0, lastBleMs = 0, bleToastUntil = 0;
volatile bool fbTriggerFall = false;
volatile float fbFallImpactG = 0.0f;

// ---------------------- BLE ----------------------------------------
BLEServer* pBleServer = nullptr;
BLECharacteristic* pBleTxChar = nullptr;
bool bleConnected = false, bleOldConnected = false;

class BleCB : public BLEServerCallbacks {
  void onConnect(BLEServer*)    override { bleConnected = true;  Serial.println("[BLE] Connected"); }
  void onDisconnect(BLEServer*) override { bleConnected = false; Serial.println("[BLE] Disconnected"); }
};

// ---------------------- MAX30102 PPG BUFFERS -----------------------
constexpr byte RATE_SIZE = 6;
constexpr int SPO2_BUF_SIZE = 60;
constexpr uint32_t WRIST_MIN_IR = 28000, WRIST_MAX_IR = 250000;

byte rates[RATE_SIZE] = {72,72,72,72,72,72}, rateSpot = 0, validRates = 0;
uint32_t irBuf[SPO2_BUF_SIZE], redBuf[SPO2_BUF_SIZE];
int spo2Idx = 0, acIdx = 0;
long lastBeatTime = 0, lastWristBeatMs = 0;
float ppgDc = 0.0f, ppgPeak = 40.0f, acHist[3] = {0,0,0};
bool wristPeak = false;

bool checkWristBeat(uint32_t ir) {
  if (ir < WRIST_MIN_IR || ir > WRIST_MAX_IR) {
    ppgDc = ir; wristPeak = false; ppgPeak = 40.0f; return false;
  }
  if (ppgDc < 100.0f) ppgDc = ir;
  ppgDc = ppgDc * 0.95f + ir * 0.05f;
  acHist[acIdx] = ir - ppgDc;
  acIdx = (acIdx + 1) % 3;
  float ac = (acHist[0] + acHist[1] + acHist[2]) / 3.0f;

  ppgPeak = (ac > ppgPeak) ? ac : max(ppgPeak * 0.995f, 22.0f);
  float thr = max(ppgPeak * 0.50f, 14.0f);
  unsigned long now = millis();

  if (ac > thr && !wristPeak && (now - lastWristBeatMs >= 340)) {
    wristPeak = true; lastWristBeatMs = now; return true;
  }
  if (ac < thr * 0.30f) wristPeak = false;
  return false;
}

// ---------------------- BUTTON & AUDIO -----------------------------
inline bool btnDown() {
  return digitalRead(CANCEL_BTN_PIN) == LOW || digitalRead(ONBOARD_BOOT_PIN) == LOW;
}

struct Tone { uint16_t f, d, w; };
void playMelody(std::initializer_list<Tone> notes) {
  for (auto &n : notes) { bandAudio.playTone(n.f, n.d); delay(n.w); }
  bandAudio.stop();
}

unsigned long lastSirenMs = 0;
bool sirenToggle = false, sirenActive = false;
int lastCountdownSec = -1;

void updateFallAudio() {
  if (watchMode == WATCH_SIREN) {
    sirenActive = true;
    if (millis() - lastSirenMs >= 90) {
      lastSirenMs = millis();
      sirenToggle = !sirenToggle;
      bandAudio.playTone(sirenToggle ? 2850 : 2450, 85);
    }
  } else if (watchMode == WATCH_COUNTDOWN) {
    if (sirenActive) { bandAudio.stop(); sirenActive = false; }
    int sec = max(0, 10 - (int)((millis() - fallCountdownStart) / 1000));
    if (sec != lastCountdownSec) {
      lastCountdownSec = sec;
      if (sec > 0) bandAudio.playTone(sec <= 3 ? 1760 : 1046, sec <= 3 ? 60 : 50);
    }
  } else if (sirenActive) {
    bandAudio.stop();
    sirenActive = false;
  }
}

// ---------------------- TELEMETRY (BLE + FIREBASE) -----------------
void buildJson(char* buf, size_t len, bool isFall, float gVal) {
  snprintf(buf, len,
    "{\"hr\":%ld,\"spo2\":%ld,\"bt\":%.1f,\"rt\":%.1f,\"hum\":%.1f,\"bat\":%d,\"fall\":%d,\"act\":\"%s\",\"g\":%.2f}",
    (long)liveHR, (long)liveSpO2, (liveBodyTemp > -50.0f) ? liveBodyTemp : 36.6f,
    liveEnvTemp, liveEnvHum, liveBatteryPct, isFall ? 1 : 0,
    isFall ? "fall" : liveMotionState, isFall ? gVal : liveAccelG);
}

void sendBle(bool isFall = false, float gVal = 0.0f) {
  if (!bleConnected || !pBleTxChar) return;
  char json[180];
  buildJson(json, sizeof(json), isFall, gVal);
  pBleTxChar->setValue((uint8_t*)json, strlen(json));
  pBleTxChar->notify();
}

bool sendFirebase(const char* path, bool isPost, const char* json) {
  if (WiFi.status() != WL_CONNECTED) return false;
  String url = String(FIREBASE_DB_URL) + path + ".json";
  if (strlen(FIREBASE_AUTH_TOKEN)) url += "?auth=" + String(FIREBASE_AUTH_TOKEN);

  WiFiClientSecure client;
  client.setInsecure();
  HTTPClient http;
  http.setTimeout(3000);
  if (!http.begin(client, url)) return false;
  http.addHeader("Content-Type", "application/json");
  int code = isPost ? http.POST((uint8_t*)json, strlen(json))
                    : http.PUT((uint8_t*)json, strlen(json));
  http.end();
  if (code >= 200 && code < 300) return true;
  Serial.printf("[FIREBASE] %s failed (HTTP %d)\n", path, code);
  return false;
}

void firebaseTask(void*) {
  unsigned long lastSync = 0;
  for (;;) {
    unsigned long now = millis();
    bool urgent = fbTriggerFall;
    if (WiFi.status() == WL_CONNECTED && (urgent || now - lastSync >= FIREBASE_SYNC_MS)) {
      lastSync = now;
      char json[180];
      buildJson(json, sizeof(json), urgent || watchMode == WATCH_SIREN, urgent ? fbFallImpactG : liveAccelG);
      if (sendFirebase("/vigilpulse/live", false, json)) Serial.println("[FIREBASE] Live synced.");
      if (urgent) {
        fbTriggerFall = false;
        if (sendFirebase("/vigilpulse/fall_alerts", true, json)) Serial.println("[FIREBASE] Fall alert logged!");
      }
    }
    vTaskDelay(pdMS_TO_TICKS(200));
  }
}

// ---------------------- MPU6050 & TINYML ---------------------------
bool writeReg(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg); Wire.write(val);
  return Wire.endTransmission() == 0;
}

inline int16_t readI16() { int16_t hi = Wire.read(); return (hi << 8) | Wire.read(); }

bool readMPU(float &ax, float &ay, float &az, float &gx, float &gy, float &gz) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B); // ACCEL_XOUT_H
  if (Wire.endTransmission(false) != 0 || Wire.requestFrom((uint8_t)MPU_ADDR, (size_t)14, true) != 14) return false;
  ax = readI16() / 8192.0f; ay = readI16() / 8192.0f; az = readI16() / 8192.0f;
  readI16(); // Skip temp
  gx = readI16() / 16.384f; gy = readI16() / 16.384f; gz = readI16() / 16.384f;
  return true;
}

bool initAndCalibrateMPU() {
  if (!writeReg(0x6B, 0x01)) return false; // PWR_MGMT_1
  delay(50);
  writeReg(0x6C, 0x00); writeReg(0x1A, 0x03); // PWR_MGMT_2, DLPF ~44Hz
  writeReg(0x1B, 0x18); writeReg(0x1C, 0x08); // +-2000 deg/s, +-4g
  writeReg(0x19, 0x09); delay(50);            // 100 Hz internal

  float sx = 0, sy = 0, sz = 0, smag = 0;
  int n = 0;
  for (int i = 0; i < 50; i++) {
    float ax, ay, az, gx, gy, gz;
    if (readMPU(ax, ay, az, gx, gy, gz)) {
      sx += gx; sy += gy; sz += gz; smag += sqrt(ax*ax + ay*ay + az*az); n++;
    }
    delay(10);
  }
  if (n > 0) {
    gx_offset = sx / n; gy_offset = sy / n; gz_offset = sz / n;
    float avg = smag / n;
    if (avg > 0.60f && avg < 1.40f) accel_scale_trim = 1.0f / avg;
  }
  return true;
}

void flushFallBuffer() {
  memset(sampleWindow, 0, sizeof(sampleWindow));
  for (int i = 0; i < WINDOW_SIZE; i++) sampleWindow[i][2] = sampleWindow[i][3] = 1.0f;
  bufferHead = totalSampled = 0;
}

inline int8_t quantizeIn(float v) { return (int8_t)constrain((int32_t)round(v / IN_SCALE) + IN_ZERO_POINT, -128, 127); }
inline float dequantizeOut(int8_t q) { return ((float)q - OUT_ZERO_POINT) * OUT_SCALE; }

// ---------------------- OLED UI GRAPHICS ---------------------------
const int8_t ECG[20] = {5,5,5,4,4,5,5,6,9,1,5,5,5,4,3,3,4,5,5,5};

void ctr(const char* s, int y) { u8g2.drawStr((128 - u8g2.getStrWidth(s)) / 2, y, s); }

int setInvert(bool inv) {
  if (inv) { u8g2.setDrawColor(1); u8g2.drawBox(0, 0, 128, 64); }
  int fg = inv ? 0 : 1;
  u8g2.setDrawColor(fg);
  return fg;
}

void chipText(const char* s, int x, int y, int h, bool blink, uint32_t t) {
  if (blink && (t % 1200) < 600) {
    u8g2.setDrawColor(1); u8g2.drawBox(x - 2, y - h, u8g2.getStrWidth(s) + 4, h + 3); u8g2.setDrawColor(0);
  }
  u8g2.drawStr(x, y, s);
  u8g2.setDrawColor(1);
}

void drawHeart(int x, int y, bool big) {
  int r = big ? 4 : 3;
  u8g2.drawDisc(x+3, y+3, r); u8g2.drawDisc(x+9, y+3, r);
  u8g2.drawTriangle(big ? x-1 : x, y+4, big ? x+13 : x+12, y+4, x+6, big ? y+14 : y+12);
}

void drawDrop(int x, int y, int r) {
  u8g2.drawTriangle(x+r, y, x, y+r+1, x+2*r, y+r+1);
  u8g2.drawDisc(x+r, y+r+1, r);
}

void drawMain(uint32_t t) {
  char b[16];
  bool walk = (strcmp(liveMotionState, "WALK") == 0);
  bool hrBad = wristContact && liveHR > 0 && (liveHR > 120 || liveHR < 50);
  bool oxBad = wristContact && liveSpO2 > 0 && liveSpO2 < 92;
  bool bdBad = liveBodyTemp > -20.0f && liveBodyTemp < 85.0f && (liveBodyTemp < 34.0f || liveBodyTemp > 38.5f);

  // Top bar: Person icon | Activity | ECG | Bluetooth
  bool f = (t / 250) % 2;
  u8g2.drawDisc(5, 2, 2); u8g2.drawLine(5, 4, 5, 8);
  if (walk) {
    u8g2.drawLine(5, 5, f ? 2 : 8, 7);  u8g2.drawLine(5, 5, f ? 8 : 2, 5);
    u8g2.drawLine(5, 8, f ? 2 : 4, 10); u8g2.drawLine(5, 8, f ? 8 : 6, 10);
  } else {
    u8g2.drawLine(3, 5, 3, 8); u8g2.drawLine(3, 8, 8, 8);
    u8g2.drawLine(8, 8, 8, 10); u8g2.drawLine(5, 5, 7, 7);
  }

  u8g2.setFont(u8g2_font_5x7_tr);
  u8g2.drawStr(14, 8, walk ? "WALKING" : "RESTING");
  if (!walk && (t / 600) % 2) u8g2.drawStr(10, 3, "z");

  int k = t / 70, py = 1 + ECG[k % 20];
  for (int i = 1; i < 23; i++) {
    int y = 1 + ECG[(i + k) % 20];
    u8g2.drawLine(58 + (i - 1) * 2, py, 58 + i * 2, y);
    py = y;
  }

  if (bleConnected || (t % 1000) <= 500) {
    if (bleConnected) {
      int dots = (t / 350) % 4;
      for (int i = 0; i < dots; i++) u8g2.drawBox(108 + i * 3, 5, 2, 2);
    }
    const int X = 120;
    u8g2.drawLine(X+3, 0, X+3, 10); u8g2.drawLine(X+3, 0, X+6, 3);
    u8g2.drawLine(X+6, 3, X, 7);    u8g2.drawLine(X, 3, X+6, 7);
    u8g2.drawLine(X+6, 7, X+3, 10);
    if (!bleConnected) u8g2.drawLine(X-1, 10, X+7, 0);
  }
  u8g2.drawHLine(0, 11, 128);

  // Middle row: Heart Rate | SpO2
  uint32_t bp = 60000UL / max((uint32_t)((wristContact && liveHR > 0) ? liveHR : 72), (uint32_t)30);
  bool pulse = (wristContact && liveHR > 0) ? ((t % bp) < bp * 0.18) : ((t % 1200) < 180);
  drawHeart(2, 24, pulse);
  u8g2.setFont(u8g2_font_4x6_tr); u8g2.drawStr(17, 19, "HEART BPM");
  u8g2.setFont(u8g2_font_fub20_tn);
  if (wristContact && liveHR > 0) { snprintf(b, sizeof(b), "%ld", (long)liveHR); chipText(b, 17, 40, 20, hrBad, t); }
  else chipText("--", 17, 40, 20, false, t);

  u8g2.drawVLine(68, 13, 29);

  drawDrop(71, 24 + (int)(sin(t / 400.0) * 1.2), 4);
  u8g2.setFont(u8g2_font_4x6_tr); u8g2.drawStr(84, 19, "SpO2");
  u8g2.setFont(u8g2_font_fub20_tn);
  if (wristContact && liveSpO2 > 0) { snprintf(b, sizeof(b), "%ld", (long)liveSpO2); chipText(b, 84, 40, 20, oxBad, t); }
  else chipText("--", 84, 40, 20, false, t);
  u8g2.setFont(u8g2_font_6x10_tr); u8g2.drawStr(118, 40, "%");

  // Bottom row: Body Temp | Room Temp | Humidity
  u8g2.drawHLine(0, 42, 128); u8g2.drawVLine(42, 44, 20); u8g2.drawVLine(85, 44, 20);
  u8g2.drawBox(4, 46, 3, 5); u8g2.drawDisc(5, 52, 2); // Thermometer
  u8g2.drawTriangle(45, 50, 49, 46, 53, 50); u8g2.drawBox(46, 50, 7, 4); // House
  u8g2.setDrawColor(0); u8g2.drawBox(48, 51, 2, 3); u8g2.setDrawColor(1);
  drawDrop(87, 46 + ((t / 500) % 2), 3);

  u8g2.setFont(u8g2_font_4x6_tr);
  u8g2.drawStr(2, 62, "BODY C"); u8g2.drawStr(45, 62, "ROOM C"); u8g2.drawStr(88, 62, "HUM %");

  u8g2.setFont(u8g2_font_6x10_tr);
  if (liveBodyTemp > -20.0f && liveBodyTemp < 85.0f) { snprintf(b, sizeof(b), "%.1f", liveBodyTemp); chipText(b, 12, 54, 8, bdBad, t); }
  else u8g2.drawStr(12, 54, "--.-");

  if (envDataValid) {
    snprintf(b, sizeof(b), "%d", (int)round(liveEnvTemp)); u8g2.drawStr(55, 54, b);
    snprintf(b, sizeof(b), "%d", (int)round(liveEnvHum));  u8g2.drawStr(98, 54, b);
  } else {
    u8g2.drawStr(55, 54, "--"); u8g2.drawStr(98, 54, "--");
  }
}

void drawCountdown(uint32_t t, int32_t rem) {
  int left = (rem + 999) / 1000;
  int fg = setInvert(left <= 3 && (t % 600) < 300);

  u8g2.drawTriangle(20, 4, 4, 32, 36, 32);
  u8g2.setDrawColor(1 - fg); u8g2.drawBox(19, 12, 3, 10); u8g2.drawBox(19, 24, 3, 3);
  u8g2.setDrawColor(fg);

  char b[8]; snprintf(b, sizeof(b), "%d", left);
  u8g2.setFont(u8g2_font_fub30_tn); u8g2.drawStr(42 + (60 - u8g2.getStrWidth(b)) / 2, 36, b);
  u8g2.setFont(u8g2_font_5x7_tr);   u8g2.drawStr(106, 36, "SEC");

  u8g2.drawFrame(2, 40, 124, 7);
  int w = constrain((int)(120L * rem / FALL_COUNTDOWN_MS), 0, 120);
  if (w > 0) u8g2.drawBox(4, 42, w, 3);

  u8g2.setFont(u8g2_font_6x10_tr); ctr("FALL DETECTED?", 56);
  u8g2.setFont(u8g2_font_5x7_tr);  if ((t % 800) < 550) ctr("PRESS BUTTON: I'M OK", 63);
  u8g2.setDrawColor(1);
}

void drawSiren(uint32_t t) {
  setInvert((t % 500) < 250);
  u8g2.drawTriangle(12, 26, 22, 18, 22, 46);
  u8g2.drawTriangle(12, 26, 12, 38, 22, 46);
  u8g2.drawBox(6, 26, 6, 12);
  int k = (t / 200) % 4;
  for (int i = 0; i < k; i++) u8g2.drawCircle(24, 32, 8 + i * 7, U8G2_DRAW_UPPER_RIGHT | U8G2_DRAW_LOWER_RIGHT);

  u8g2.setFont(u8g2_font_fub14_tr); u8g2.drawStr(50, 30, "SIREN");
  u8g2.setFont(u8g2_font_6x10_tr);  u8g2.drawStr(50, 43, "ALERT SENT");
  u8g2.setFont(u8g2_font_5x7_tr);   ctr("PRESS TO STOP", 60);
  u8g2.setDrawColor(1);
}

void drawFallCancelled() {
  u8g2.setDrawColor(1);
  u8g2.drawRFrame(2, 2, 124, 60, 3); u8g2.drawRFrame(4, 4, 120, 56, 2);
  u8g2.setFont(u8g2_font_5x7_tr);   ctr("FALSE ALARM CLEARED", 14);
  u8g2.drawHLine(8, 18, 112);
  u8g2.setFont(u8g2_font_fub14_tr); ctr("CANCELLED", 38);
  u8g2.setFont(u8g2_font_5x7_tr);   ctr("NO ALERT SENT", 54);
}

void drawBleToast(uint32_t t) {
  u8g2.setDrawColor(1);
  u8g2.drawRFrame(1, 1, 126, 62, 3); u8g2.drawRFrame(3, 3, 122, 58, 2);
  int cx = 14, cy = 24;
  u8g2.drawVLine(cx+6, cy-8, 17); u8g2.drawVLine(cx+7, cy-8, 17);
  u8g2.drawLine(cx+6, cy, cx+12, cy-5); u8g2.drawLine(cx+12, cy-5, cx+1, cy+6);
  u8g2.drawLine(cx+6, cy, cx+12, cy+5); u8g2.drawLine(cx+12, cy+5, cx+1, cy-6);
  for (int w = 0; w <= (int)((t / 300) % 3); w++) {
    u8g2.drawCircle(cx+6, cy, 10 + w * 4, U8G2_DRAW_UPPER_RIGHT | U8G2_DRAW_LOWER_RIGHT);
  }
  u8g2.setFont(u8g2_font_5x7_tr);   u8g2.drawStr(42, 16, "BLUETOOTH");
  u8g2.setFont(u8g2_font_fub14_tr); u8g2.drawStr(42, 34, "PAIRED!");
  u8g2.setFont(u8g2_font_4x6_tr);   u8g2.drawStr(42, 46, "LINK: ACTIVE");
  u8g2.drawStr(14, 56, "Live Telemetry Synchronized");
}

// ---------------------- SETUP --------------------------------------
void setup() {
  Serial.begin(115200);
  delay(200);
  pinMode(CANCEL_BTN_PIN, INPUT_PULLUP);
  pinMode(ONBOARD_BOOT_PIN, INPUT_PULLUP);
  bandAudio.init(BUZZER_PIN);

  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(400000);
  delay(100);
  u8g2.begin(); u8g2.setBusClock(400000); u8g2.setFontMode(1);

  // DS18B20, DHT11, MAX30102, MPU6050
  tempSensor.begin(); tempSensor.setWaitForConversion(false);
  if (tempSensor.getDeviceCount() > 0) {
    tempFound = tempPending = true;
    tempSensor.requestTemperatures();
    lastTempReqMs = millis();
  }
  dht.begin();
  if (particleSensor.begin(Wire, I2C_SPEED_STANDARD)) {
    particleSensor.setup(0x60, 4, 2, 400, 411, 8192);
    particleSensor.setPulseAmplitudeRed(0x55);
    particleSensor.setPulseAmplitudeIR(0x75);
    particleSensor.setPulseAmplitudeGreen(0);
  }
  if (!initAndCalibrateMPU()) Serial.println("[ERROR] MPU6050 Init Failed!");

  // TinyML
  auto* model = tflite::GetModel(fall_detection_model_data);
  static tflite::AllOpsResolver resolver;
  static tflite::MicroInterpreter static_interp(model, resolver, tensor_arena, TENSOR_ARENA_SIZE);
  interpreter = &static_interp;
  if (model->version() != TFLITE_SCHEMA_VERSION || interpreter->AllocateTensors() != kTfLiteOk) {
    while (1) { Serial.println("[TinyML ERROR]"); delay(2000); }
  }
  input_tensor = interpreter->input(0);
  output_tensor = interpreter->output(0);
  flushFallBuffer();

  // BLE
  BLEDevice::init(BLE_DEVICE_NAME);
  pBleServer = BLEDevice::createServer();
  pBleServer->setCallbacks(new BleCB());
  auto* svc = pBleServer->createService(BLE_SERVICE_UUID);
  pBleTxChar = svc->createCharacteristic(BLE_CHARACTERISTIC_UUID_TX, BLECharacteristic::PROPERTY_NOTIFY);
  pBleTxChar->addDescriptor(new BLE2902());
  svc->createCharacteristic(BLE_CHARACTERISTIC_UUID_RX, BLECharacteristic::PROPERTY_WRITE);
  svc->start();
  auto* adv = BLEDevice::getAdvertising();
  adv->addServiceUUID(BLE_SERVICE_UUID); adv->setScanResponse(true);
  adv->setMinPreferred(0x06); adv->setMinPreferred(0x12);
  BLEDevice::startAdvertising();

  // Wi-Fi & Firebase Core 0 Task
  WiFi.mode(WIFI_STA); WiFi.setAutoReconnect(true); WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  xTaskCreatePinnedToCore(firebaseTask, "FirebaseTask", 8192, nullptr, 1, nullptr, 0);

  lastSampleTimeUs = micros();
  Serial.println("[SYSTEM] VigilPulse ready.");
}

// ---------------------- MAIN LOOP ----------------------------------
void loop() {
  unsigned long nowUs = micros();
  uint32_t nowMs = millis();

  // 1. Fall Alarm & Button Controls
  if (watchMode == WATCH_COUNTDOWN) {
    if (btnDown()) {
      watchMode = WATCH_CANCELLED;
      fallCancelledStart = nowMs;
      fallRefractoryUntil = nowMs + FALL_REFRACTORY_MS;
      flushFallBuffer(); bandAudio.stop();
      playMelody({{1760,90,110}, {2793,180,200}});
      sendBle(false, 1.0f);
      Serial.println("[CANCEL] False alarm cancelled.");
    } else if (nowMs - fallCountdownStart >= FALL_COUNTDOWN_MS) {
      watchMode = WATCH_SIREN;
      fallConfirmedStart = nowMs; lastSirenMs = 0;
      fallRefractoryUntil = nowMs + FALL_REFRACTORY_MS + COOLDOWN_MS;
      flushFallBuffer();
      sendBle(true, pendingFallImpactG);
      fbFallImpactG = pendingFallImpactG; fbTriggerFall = true;
      Serial.println("[ALERT] Fall confirmed!");
    }
  } else if (watchMode == WATCH_SIREN && (btnDown() || nowMs - fallConfirmedStart > COOLDOWN_MS)) {
    watchMode = WATCH_FACE;
    fallRefractoryUntil = nowMs + FALL_REFRACTORY_MS;
    flushFallBuffer(); bandAudio.stop(); sendBle(false, 1.0f);
  }

  // 2. MPU6050 Sampling (50 Hz) & TinyML Fall Inference
  if (nowUs - lastSampleTimeUs >= SAMPLE_INTERVAL_US) {
    lastSampleTimeUs = nowUs;
    float ax, ay, az, gx, gy, gz;
    if (readMPU(ax, ay, az, gx, gy, gz)) {
      ax *= accel_scale_trim; ay *= accel_scale_trim; az *= accel_scale_trim;
      float amag = sqrt(ax*ax + ay*ay + az*az);
      float gxn = (gx - gx_offset) / 100.0f, gyn = (gy - gy_offset) / 100.0f, gzn = (gz - gz_offset) / 100.0f;
      float gmag = sqrt(gxn*gxn + gyn*gyn + gzn*gzn);

      float row[8] = {ax, ay, az, amag, gxn, gyn, gzn, gmag};
      memcpy(sampleWindow[bufferHead], row, sizeof(row));
      bufferHead = (bufferHead + 1) % WINDOW_SIZE;
      if (totalSampled < WINDOW_SIZE) totalSampled++;
      liveAccelG = amag;
    }

    static int stride = 0;
    if (totalSampled >= WINDOW_SIZE && ++stride >= 5) {
      stride = 0;
      if (watchMode == WATCH_FACE && nowMs >= fallRefractoryUntil) {
        constexpr int POST = 30;
        float peakG = 0, sumP = 0, sumSqP = 0, maxP = 0;
        for (int k = POST; k < min(WINDOW_SIZE, 65); k++) {
          peakG = max(peakG, sampleWindow[(bufferHead - 1 - k + WINDOW_SIZE) % WINDOW_SIZE][3]);
        }
        for (int k = 0; k < POST; k++) {
          float g = sampleWindow[(bufferHead - 1 - k + WINDOW_SIZE) % WINDOW_SIZE][3];
          sumP += g; sumSqP += g * g; maxP = max(maxP, g);
        }
        float meanP = sumP / POST, varP = max(0.0f, sumSqP / POST - meanP * meanP);
        bool quiet = varP < 0.15f && meanP >= 0.68f && meanP <= 1.40f && maxP < 1.58f;

        for (int t = 0, r = bufferHead; t < WINDOW_SIZE; t++, r = (r + 1) % WINDOW_SIZE) {
          for (int c = 0; c < NUM_CHANNELS; c++) {
            input_tensor->data.int8[t * NUM_CHANNELS + c] = quantizeIn(sampleWindow[r][c]);
          }
        }
        interpreter->Invoke();
        float prob = dequantizeOut(output_tensor->data.int8[0]);

        if (prob >= FALL_THRESHOLD && peakG >= MIN_FALL_IMPACT_G && quiet) {
          watchMode = WATCH_COUNTDOWN;
          fallCountdownStart = nowMs; lastCountdownSec = -1; pendingFallImpactG = peakG;
          Serial.printf("[FALL TRIGGER] Impact: %.2fg | Prob: %.2f\n", peakG, prob);
        } else {
          liveMotionState = (liveAccelG > 1.30f || peakG > 1.60f) ? "WALK" : "REST";
        }
      } else {
        liveMotionState = (liveAccelG > 1.25f) ? "WALK" : "REST";
      }
    }
  }

  // 3. MAX30102 Heart Rate & SpO2
  particleSensor.check();
  while (particleSensor.available()) {
    uint32_t ir = particleSensor.getFIFOIR(), red = particleSensor.getFIFORed();
    particleSensor.nextSample();

    if (ir < WRIST_MIN_IR) {
      wristContact = false; liveHR = liveSpO2 = spo2Idx = validRates = 0; ppgDc = 0;
    } else {
      wristContact = true;
      if (checkWristBeat(ir)) {
        long dt = nowMs - lastBeatTime; lastBeatTime = nowMs;
        float bpm = 60000.0f / dt;
        if (bpm >= 45.0f && bpm <= 175.0f) {
          rates[rateSpot] = (byte)round(bpm);
          rateSpot = (rateSpot + 1) % RATE_SIZE;
          if (validRates < RATE_SIZE) validRates++;
          if (validRates >= 3) {
            byte s[RATE_SIZE]; memcpy(s, rates, RATE_SIZE);
            std::sort(s, s + RATE_SIZE);
            int sum = 0; for (int i = 1; i < RATE_SIZE - 1; i++) sum += s[i];
            liveHR = sum / (RATE_SIZE - 2);
          } else {
            liveHR = (int32_t)round(bpm);
          }
        }
      }

      irBuf[spo2Idx] = ir; redBuf[spo2Idx] = red;
      if (++spo2Idx >= SPO2_BUF_SIZE) {
        spo2Idx = 0;
        uint32_t minIR = irBuf[0], maxIR = irBuf[0], minR = redBuf[0], maxR = redBuf[0];
        uint64_t sumIR = 0, sumR = 0;
        for (int i = 0; i < SPO2_BUF_SIZE; i++) {
          sumIR += irBuf[i]; sumR += redBuf[i];
          minIR = min(minIR, irBuf[i]); maxIR = max(maxIR, irBuf[i]);
          minR  = min(minR, redBuf[i]); maxR  = max(maxR, redBuf[i]);
        }
        float dcIR = (float)sumIR / SPO2_BUF_SIZE, acIR = maxIR - minIR;
        if (dcIR > 25000.0f && acIR > 20.0f) {
          float ratio = ((maxR - minR) / ((float)sumR / SPO2_BUF_SIZE)) / (acIR / dcIR);
          float spo2 = constrain(108.0f - 22.0f * ratio, 91.0f, 99.0f);
          liveSpO2 = (liveSpO2 == 0) ? (int32_t)round(spo2) : (int32_t)round(liveSpO2 * 0.7f + spo2 * 0.3f);
        }
      }
    }
  }

  // 4. DS18B20 (2s) & DHT11 (2.5s)
  if (tempFound) {
    if (tempPending && nowMs - lastTempReqMs >= 750) {
      float t = tempSensor.getTempCByIndex(0);
      if (t > -55.0f && t < 125.0f && t != DEVICE_DISCONNECTED_C) liveBodyTemp = t;
      tempPending = false;
    } else if (!tempPending && nowMs - lastTempReqMs >= 2000) {
      tempSensor.requestTemperatures(); tempPending = true; lastTempReqMs = nowMs;
    }
  }
  if (nowMs - lastDhtMs >= 2500) {
    lastDhtMs = nowMs;
    float h = dht.readHumidity(), t = dht.readTemperature();
    if (!isnan(h) && !isnan(t) && h > 0.0f && h <= 100.0f) {
      liveEnvHum = h; liveEnvTemp = t; envDataValid = true;
    }
  }

  // 5. Audio & OLED (~30 FPS)
  bandAudio.update(nowMs);
  updateFallAudio();

  if (nowMs - lastOledMs >= 33) {
    lastOledMs = nowMs;
    u8g2.clearBuffer();
    if (watchMode == WATCH_FACE) {
      if (nowMs < bleToastUntil) drawBleToast(nowMs); else drawMain(nowMs);
    } else if (watchMode == WATCH_COUNTDOWN) {
      drawCountdown(nowMs, max((int32_t)0, (int32_t)(FALL_COUNTDOWN_MS - (nowMs - fallCountdownStart))));
    } else if (watchMode == WATCH_SIREN) {
      drawSiren(nowMs);
    } else {
      drawFallCancelled();
      if (nowMs - fallCancelledStart >= CANCEL_DISPLAY_MS) watchMode = WATCH_FACE;
    }
    u8g2.sendBuffer();

    static unsigned long lastDiag = 0;
    if (nowMs - lastDiag >= 1000) {
      lastDiag = nowMs;
      Serial.printf("[BAND] HR:%2ld | SpO2:%2ld%% | Body:%4.1fC | Room:%2.0fC | BLE:%s | WiFi:%s | Act:%s\n",
        (long)liveHR, (long)liveSpO2, liveBodyTemp, liveEnvTemp,
        bleConnected ? "ON" : "OFF", WiFi.status() == WL_CONNECTED ? "ON" : "OFF", liveMotionState);
    }
  }

  // 6. BLE State & Telemetry (1.5s)
  if (!bleConnected && bleOldConnected) {
    delay(20); pBleServer->startAdvertising(); bleOldConnected = false;
    playMelody({{1318,90,105}, {1046,140,150}});
  } else if (bleConnected && !bleOldConnected) {
    bleOldConnected = true; bleToastUntil = nowMs + 2000;
    playMelody({{784,75,85}, {1046,75,85}, {1318,75,85}, {1568,180,195}});
  }
  if (bleConnected && nowMs - lastBleMs >= 1500) {
    lastBleMs = nowMs;
    sendBle(watchMode == WATCH_SIREN, liveAccelG);
  }
}