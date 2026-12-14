// SPDX-License-Identifier: MIT
// UNO Q UFO YOLO & Bluetooth Car Controller
// Smooth 120x120 -> 240x240 2-band DEFLATE video + composited circular HUD
//
// Exact Wiring (STM32U585 MCU Header - 3.3V Logic):
//   GC9A01A:     VCC -> 3.3V, GND -> GND, SCL -> D13, SDA -> D11, CS -> D10, DC -> D8, RST -> D9
//   Joystick:    VCC -> 3.3V, GND -> GND, VRx -> A0, VRy -> A1, SW -> D2 (INPUT_PULLUP)
//   D3 Button:   One leg -> D3 (INPUT_PULLUP), other leg -> GND (triggers Rover LLM & shows reply on TFT)

#include <SPI.h>
#include <Adafruit_GFX.h>
#include <Adafruit_GC9A01A.h>
#include <Arduino_LED_Matrix.h>
#include <Arduino_RouterBridge.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include "puff.h"

#define TFT_CS   10
#define TFT_DC    8
#define TFT_RST   9

#define JOY_X        A0
#define JOY_Y        A1
#define JOY_SW        2
#define MSG_BTN_PIN   3  // Push button to GND (INPUT_PULLUP) -> triggers Rover AI LLM & shows reply on TFT

#define SCREEN_W 240
#define SCREEN_H 240

// 120x120 scaled 2x -> 240x240 edge-to-edge circular FPV video + 16-row SPI burst flush
#define VID_W        120
#define VID_H        120
#define VID_W_LO      60
#define COMP_BUF_MAX 8192

#define MODE_XOR       0x01
#define MODE_LOW_HALF  0x02
#define MODE_INTERLACE 0x04
#define MODE_ODD_FIELD 0x08

#define C_BLACK   0x0000
#define C_BG      0x0842
#define C_PANEL   0x10A5
#define C_BORDER  0x2A6C
#define C_WHITE   0xFFFF
#define C_SILVER  0xCE79
#define C_CYAN    0x07FF
#define C_GREEN   0x27E8
#define C_AMBER   0xFD20
#define C_RED     0xF8A4
#define C_BLUE    0x1C9F
#define C_YELLOW  0xFFE0

Adafruit_GC9A01A tft(TFT_CS, TFT_DC, TFT_RST);
Arduino_LED_Matrix matrix;

// 240x240 composited framebuffer + 8x8 circular dirty-tile SPI flusher (with checkerboard motion cap)
alignas(4) static uint16_t fbPixels[SCREEN_W * SCREEN_H];
static constexpr int TILE_SZ = 8;
static constexpr int TILES_X = SCREEN_W / TILE_SZ; // 30
static constexpr int TILES_Y = SCREEN_H / TILE_SZ; // 30
static constexpr int NUM_TILES = TILES_X * TILES_Y; // 900
static constexpr int MAX_TILES_PER_FLUSH = 130;    // ~16.6 KB cap (~44 ms max SPI burst even during 360 pan)
static uint32_t tileHashes[NUM_TILES];
static bool tileDirty[NUM_TILES];
static bool tileInCircle[NUM_TILES];
static bool tilesValid = false;
static bool hasPendingTiles = false;
static uint8_t flushPhase = 0;
alignas(4) static uint8_t tileTxBuf[TILE_SZ * TILE_SZ * 2];

class RoundFB : public Adafruit_GFX {
public:
  RoundFB() : Adafruit_GFX(SCREEN_W, SCREEN_H) {}

  void drawPixel(int16_t x, int16_t y, uint16_t color) override {
    if ((uint16_t)x >= SCREEN_W || (uint16_t)y >= SCREEN_H) return;
    fbPixels[y * SCREEN_W + x] = color;
  }

  void fillScreen(uint16_t color) override {
    uint32_t pair = ((uint32_t)color << 16) | (uint32_t)color;
    uint32_t *dst = (uint32_t *)fbPixels;
    constexpr int N32 = (SCREEN_W * SCREEN_H) / 2;
    for (int i = 0; i < N32; ++i) dst[i] = pair;
  }

  void drawFastHLine(int16_t x, int16_t y, int16_t w, uint16_t color) override {
    if (y < 0 || y >= SCREEN_H || w <= 0) return;
    int16_t x1 = x + w - 1;
    if (x < 0) x = 0;
    if (x1 >= SCREEN_W) x1 = SCREEN_W - 1;
    if (x > x1) return;
    uint16_t *row = &fbPixels[y * SCREEN_W + x];
    int16_t n = x1 - x + 1;
    while (n--) *row++ = color;
  }

  void drawFastVLine(int16_t x, int16_t y, int16_t h, uint16_t color) override {
    if (x < 0 || x >= SCREEN_W || h <= 0) return;
    int16_t y1 = y + h - 1;
    if (y < 0) y = 0;
    if (y1 >= SCREEN_H) y1 = SCREEN_H - 1;
    if (y > y1) return;
    uint16_t *col = &fbPixels[y * SCREEN_W + x];
    int16_t n = y1 - y + 1;
    while (n--) {
      *col = color;
      col += SCREEN_W;
    }
  }

  void fillRect(int16_t x, int16_t y, int16_t w, int16_t h, uint16_t color) override {
    if (w <= 0 || h <= 0) return;
    int16_t x1 = x + w - 1;
    int16_t y1 = y + h - 1;
    if (x < 0) x = 0;
    if (y < 0) y = 0;
    if (x1 >= SCREEN_W) x1 = SCREEN_W - 1;
    if (y1 >= SCREEN_H) y1 = SCREEN_H - 1;
    if (x > x1 || y > y1) return;
    int16_t rw = x1 - x + 1;
    for (int16_t yy = y; yy <= y1; ++yy) {
      uint16_t *row = &fbPixels[yy * SCREEN_W + x];
      for (int16_t i = 0; i < rw; ++i) row[i] = color;
    }
  }
};

static RoundFB fb;

static void initTileCircleMask() {
  for (int ty = 0; ty < TILES_Y; ++ty) {
    int y0 = ty * TILE_SZ;
    int y1 = y0 + TILE_SZ - 1;
    int cy = (120 < y0) ? y0 : ((120 > y1) ? y1 : 120);
    int dy = cy - 120;
    for (int tx = 0; tx < TILES_X; ++tx) {
      int x0 = tx * TILE_SZ;
      int x1 = x0 + TILE_SZ - 1;
      int cx = (120 < x0) ? x0 : ((120 > x1) ? x1 : 120);
      int dx = cx - 120;
      tileInCircle[ty * TILES_X + tx] = (dx * dx + dy * dy) <= (123 * 123);
      tileDirty[ty * TILES_X + tx] = false;
    }
  }
}

static unsigned long flushCircularDirtyTiles() {
  unsigned long t0 = millis();
  int dirtyCount = 0;

  for (int idx = 0; idx < NUM_TILES; ++idx) {
    if (!tileInCircle[idx]) continue;
    int ty = idx / TILES_X;
    int tx = idx % TILES_X;
    int y0 = ty * TILE_SZ;
    int x0 = tx * TILE_SZ;

    uint32_t h = 2166136261u;
    for (int r = 0; r < TILE_SZ; ++r) {
      const uint32_t *row32 = (const uint32_t *)&fbPixels[(y0 + r) * SCREEN_W + x0];
      for (int c = 0; c < (TILE_SZ / 2); ++c) {
        h = (h ^ row32[c]) * 16777619u;
      }
    }
    if (!tilesValid || tileHashes[idx] != h) {
      tileHashes[idx] = h;
      tileDirty[idx] = true;
    }
    if (tileDirty[idx]) dirtyCount++;
  }

  if (dirtyCount == 0) {
    hasPendingTiles = false;
    tilesValid = true;
    return millis() - t0;
  }

  bool checkerboardOnly = (dirtyCount > MAX_TILES_PER_FLUSH);
  flushPhase ^= 1;
  bool began = false;
  int flushed = 0;

  for (int ty = 0; ty < TILES_Y && flushed < MAX_TILES_PER_FLUSH; ++ty) {
    for (int tx = 0; tx < TILES_X && flushed < MAX_TILES_PER_FLUSH; ++tx) {
      int idx = ty * TILES_X + tx;
      if (!tileDirty[idx]) continue;
      if (checkerboardOnly && (((tx + ty) & 1) != flushPhase)) continue;

      tileDirty[idx] = false;
      flushed++;

      if (!began) {
        tft.startWrite();
        began = true;
      }
      int y0 = ty * TILE_SZ;
      int x0 = tx * TILE_SZ;
      uint8_t *dst = tileTxBuf;
      for (int r = 0; r < TILE_SZ; ++r) {
        const uint16_t *row = &fbPixels[(y0 + r) * SCREEN_W + x0];
        for (int c = 0; c < TILE_SZ; ++c) {
          uint16_t p = row[c];
          *dst++ = (uint8_t)(p >> 8);
          *dst++ = (uint8_t)(p & 0xFF);
        }
      }
      tft.setAddrWindow((uint16_t)x0, (uint16_t)y0, TILE_SZ, TILE_SZ);
      SPI.transfer(tileTxBuf, sizeof(tileTxBuf));
    }
  }

  if (began) tft.endWrite();
  hasPendingTiles = (flushed < dirtyCount);
  tilesValid = true;
  return millis() - t0;
}

static void drawCentered(int16_t cx, int16_t y, const char *txt, uint16_t col, uint8_t size) {
  int16_t len = (int16_t)strlen(txt);
  int16_t w = (len > 0) ? (len * 6 - 1) * (int16_t)size : 0;
  fb.setTextSize(size);
  fb.setTextColor(col);
  fb.setCursor(cx - w / 2, y);
  fb.print(txt);
}

// ============================================================================
// SINGLE-FRAME 120x120 3-TIER VIDEO BUFFERS
// ============================================================================
static uint16_t stagingPal565[256];
static uint16_t localPal565[256];
static uint8_t rxCompBuf[COMP_BUF_MAX];
static uint8_t workCompBuf[COMP_BUF_MAX];
static uint8_t decompBuf[VID_W * VID_H];
static uint8_t curIdx[VID_W * VID_H];

static struct k_mutex stateMutex;
static volatile uint32_t rxByteCount = 0;
static volatile uint32_t workLen = 0;
static volatile int workFlags = 0;
static volatile uint32_t workSeq = 0;
static volatile bool workPending = false;
static volatile bool stagingPalDirty = false;
static volatile bool hasAnyFrame = false;
static volatile bool frameNeedsComposite = true;
static volatile uint32_t totalFramesRx = 0;
static volatile uint32_t badFramesRx = 0;
static volatile int pendingJoyAct = -1;

static unsigned long lastFlushMs = 0;
static unsigned long tftFramesInWindow = 0;
static unsigned long fpsWindowStartMs = 0;
static unsigned long tftFpsX10 = 0;

// Car / Vision / Link HUD State
static volatile int hudAutoMode = 0;
static volatile int hudCamOk = 0;
static volatile int hudBtOk = 0;
static volatile int hudAlignDeg = 0; // Rotated +45 deg CW back to flat 0 deg default (live adjustable)
static char hudCmd[14] = "STOP";
static char hudYolo[28] = "YOLO 24/7 SCAN";
static char hudCustomMsg[28] = "";
static uint8_t d3MsgIdx = 0;
static const char *const D3_PRESETS[6] = {
  "",
  "FIELD OK - READY",
  "PLANT SCAN ACTIVE",
  "HOLD SW: AUTO NAV",
  "CHECK SOIL & TEMP",
  "RETURN TO BASE"
};
static volatile bool hudDirty = true;

static int cachedAlignDeg = 9999;
static int32_t rotCosQ12 = 4096;
static int32_t rotSinQ12 = 0;
static GFXcanvas1 hudTxtCanvas(144, 9);

static void initFallbackPalette() {
  for (int c = 0; c < 256; ++c) {
    uint16_t r5 = (((c >> 5) & 7u) * 31u + 3u) / 7u;
    uint16_t g6 = (((c >> 2) & 7u) * 63u + 3u) / 7u;
    uint16_t b5 = ((c & 3u) * 31u + 1u) / 3u;
    uint16_t col = (uint16_t)((r5 << 11) | (g6 << 5) | b5);
    stagingPal565[c] = col;
    localPal565[c] = col;
  }
}

// ============================================================================
// JOYSTICK SAMPLING & HOLD/CLICK LOGIC
// ============================================================================
struct JoyState {
  int rawX = 2048;
  int rawY = 2048;
  int centerX = 2048;
  int centerY = 2048;
  bool flipX = false;
  bool flipY = true;
  bool swapXY = false;
  float x = 0.0f;
  float y = 0.0f;
  bool swDown = false;
  bool swPrev = false;
  bool swPressed = false;
  bool swReleased = false;
  bool holdConsumed = false;
  bool swClickEvent = false;
  unsigned long swPressStartMs = 0;
};

static JoyState joy;
static bool msgBtnStable = false;
static bool msgBtnLastRaw = false;
static unsigned long msgBtnChangeMs = 0;

static bool pollMsgButtonEdge(unsigned long nowMs) {
  if (nowMs < 1500UL) {
    msgBtnStable = (digitalRead(MSG_BTN_PIN) == LOW);
    msgBtnLastRaw = msgBtnStable;
    msgBtnChangeMs = nowMs;
    return false;
  }
  bool rawDown = (digitalRead(MSG_BTN_PIN) == LOW);
  if (rawDown != msgBtnLastRaw) {
    msgBtnLastRaw = rawDown;
    msgBtnChangeMs = nowMs;
  }
  if ((nowMs - msgBtnChangeMs) >= 45UL && rawDown != msgBtnStable) {
    msgBtnStable = rawDown;
    if (msgBtnStable) return true;
  }
  return false;
}

static float normAxis(int raw, int center) {
  int delta = raw - center;
  int span = (delta >= 0) ? (4095 - center) : center;
  if (span < 250) span = 250;
  float v = (float)delta / (float)span;
  const float dz = 0.14f;
  if (fabsf(v) < dz) return 0.0f;
  float s = (fabsf(v) - dz) / (1.0f - dz);
  return constrain((v >= 0.0f) ? s : -s, -1.0f, 1.0f);
}

static void calibrateJoystickCenter() {
  long sx = 0, sy = 0;
  for (int i = 0; i < 16; ++i) {
    sx += analogRead(JOY_X);
    sy += analogRead(JOY_Y);
    delay(2);
  }
  k_mutex_lock(&stateMutex, K_FOREVER);
  joy.centerX = constrain((int)(sx / 16L), 500, 3600);
  joy.centerY = constrain((int)(sy / 16L), 500, 3600);
  k_mutex_unlock(&stateMutex);
}

static void updateJoystick(unsigned long nowMs) {
  int rx = analogRead(JOY_X);
  int ry = analogRead(JOY_Y);
  bool nextSw = (digitalRead(JOY_SW) == LOW);

  k_mutex_lock(&stateMutex, K_FOREVER);
  joy.rawX = rx;
  joy.rawY = ry;
  float nx = normAxis(rx, joy.centerX);
  float ny = normAxis(ry, joy.centerY);
  if (joy.swapXY) { float t = nx; nx = ny; ny = t; }
  if (joy.flipX) nx = -nx;
  if (joy.flipY) ny = -ny;
  joy.x = nx;
  joy.y = ny;

  joy.swPrev = joy.swDown;
  joy.swDown = nextSw;
  joy.swPressed = (!joy.swPrev && joy.swDown);
  joy.swReleased = (joy.swPrev && !joy.swDown);
  joy.swClickEvent = false;
  if (joy.swPressed) {
    joy.swPressStartMs = nowMs;
    joy.holdConsumed = false;
  }
  if (joy.swReleased && !joy.holdConsumed) {
    joy.swClickEvent = true;
  }
  k_mutex_unlock(&stateMutex);
}

static MsgPack::str_t formatJoyCsv() {
  k_mutex_lock(&stateMutex, K_FOREVER);
  int rx = joy.rawX;
  int ry = joy.rawY;
  int sw = joy.swDown ? 1 : 0;
  int cx = joy.centerX;
  int cy = joy.centerY;
  int flags = (joy.flipX ? 1 : 0) | (joy.flipY ? 2 : 0) | (joy.swapXY ? 4 : 0);
  unsigned long flMs = lastFlushMs;
  unsigned long fps10 = tftFpsX10;
  uint32_t frames = totalFramesRx;
  uint32_t bad = badFramesRx;
  int am = hudAutoMode;
  k_mutex_unlock(&stateMutex);

  char buf[96];
  snprintf(buf, sizeof(buf), "%d,%d,%d,%d,%d,%d,%lu,%lu,%lu,%lu,%d",
           rx, ry, sw, cx, cy, flags, flMs, fps10,
           (unsigned long)frames, (unsigned long)bad, am);
  return MsgPack::str_t(buf);
}

// ============================================================================
// COMPOSITING VIDEO + CIRCULAR HUD INTO SRAM
// ============================================================================
static inline uint16_t avg565(uint16_t a, uint16_t b) {
  return (uint16_t)((a & b) + (((a ^ b) & 0xF7DEu) >> 1));
}

static void renderVideoToFb() {
  // Camera output ONLY in Manual mode (hudAutoMode == 0).
  // MiDaS depth heatmap shows in Autopilot mode (hudAutoMode == 2).
  // YOLO (1) and Route (3) show a pure telemetry + message screen.
  if (hudAutoMode != 0 && hudAutoMode != 2) {
    fb.fillScreen(C_BG);
    return;
  }
  if (!hasAnyFrame) {
    fb.fillScreen(C_BG);
    if (hudAutoMode == 2) {
      drawCentered(120, 96, "AUTOPILOT MIDAS", C_GREEN, 2);
      drawCentered(120, 120, "DEPTH VISION ACTIVE", C_SILVER, 1);
      drawCentered(120, 138, "LOADING DEPTH MAP...", C_YELLOW, 1);
    } else {
      drawCentered(120, 96, "MANUAL FPV MODE", C_CYAN, 2);
      drawCentered(120, 120, "CAMERA FEED LIVE ONLY HERE", C_SILVER, 1);
      drawCentered(120, 138, "CONNECTING STREAM...", C_YELLOW, 1);
    }
    return;
  }

  for (int y = 0; y < VID_H; ++y) {
    const uint8_t *row0 = &curIdx[y * VID_W];
    const uint8_t *row1 = (y < (VID_H - 1)) ? &curIdx[(y + 1) * VID_W] : row0;
    uint16_t *dst0 = &fbPixels[(y * 2) * SCREEN_W];
    uint16_t *dst1 = &fbPixels[(y * 2 + 1) * SCREEN_W];

    uint16_t p00 = localPal565[row0[0]];
    uint16_t p10 = localPal565[row1[0]];
    for (int x = 0; x < (VID_W - 1); ++x) {
      uint16_t p01 = localPal565[row0[x + 1]];
      uint16_t p11 = localPal565[row1[x + 1]];
      uint16_t h0 = avg565(p00, p01);
      uint16_t h1 = avg565(p10, p11);
      uint16_t v0 = avg565(p00, p10);
      uint16_t vc = avg565(h0, h1);
      int x2 = x * 2;
      dst0[x2]     = p00;
      dst0[x2 + 1] = h0;
      dst1[x2]     = v0;
      dst1[x2 + 1] = vc;
      p00 = p01;
      p10 = p11;
    }
    int lastX = (VID_W - 1) * 2;
    uint16_t vLast = avg565(p00, p10);
    dst0[lastX]     = p00;
    dst0[lastX + 1] = p00;
    dst1[lastX]     = vLast;
    dst1[lastX + 1] = vLast;
  }
}

static void updateAlignTransform() {
  int deg = hudAlignDeg;
  if (deg == cachedAlignDeg) return;
  cachedAlignDeg = deg;
  float rad = (float)(-deg) * 0.0174532925f;
  rotCosQ12 = (int32_t)lroundf(cosf(rad) * 4096.0f);
  rotSinQ12 = (int32_t)lroundf(sinf(rad) * 4096.0f);
}

static inline void rotForward(int ux, int uy, int *sx, int *sy) {
  int dx = ux - 120;
  int dy = uy - 120;
  *sx = 120 + (int)((dx * rotCosQ12 + dy * rotSinQ12 + 2048) >> 12);
  *sy = 120 + (int)((-dx * rotSinQ12 + dy * rotCosQ12 + 2048) >> 12);
}

static void drawRotCapsulePill(int ucx, int ucy, int pw, int ph, int r, uint16_t fillCol, uint16_t borderCol) {
  int halfW = pw / 2;
  int halfH = ph / 2;
  int inW = halfW - r;
  int inH = halfH - r;
  if (inW < 0) inW = 0;
  if (inH < 0) inH = 0;
  int r2 = r * r;
  int rIn2 = (r > 1) ? (r - 1) * (r - 1) : 0;

  int sx0, sy0, sx1, sy1, sx2, sy2, sx3, sy3;
  rotForward(ucx - halfW - 1, ucy - halfH - 1, &sx0, &sy0);
  rotForward(ucx + halfW + 1, ucy - halfH - 1, &sx1, &sy1);
  rotForward(ucx - halfW - 1, ucy + halfH + 1, &sx2, &sy2);
  rotForward(ucx + halfW + 1, ucy + halfH + 1, &sx3, &sy3);

  int minX = max(0, min(min(sx0, sx1), min(sx2, sx3)) - 1);
  int maxX = min(SCREEN_W - 1, max(max(sx0, sx1), max(sx2, sx3)) + 1);
  int minY = max(0, min(min(sy0, sy1), min(sy2, sy3)) - 1);
  int maxY = min(SCREEN_H - 1, max(max(sy0, sy1), max(sy2, sy3)) + 1);

  for (int sy = minY; sy <= maxY; ++sy) {
    int dy = sy - 120;
    for (int sx = minX; sx <= maxX; ++sx) {
      int dx = sx - 120;
      if ((dx * dx + dy * dy) > (117 * 117)) continue;
      int ux = 120 + (int)((dx * rotCosQ12 - dy * rotSinQ12 + 2048) >> 12);
      int uy = 120 + (int)((dx * rotSinQ12 + dy * rotCosQ12 + 2048) >> 12);
      int ax = abs(ux - ucx);
      int ay = abs(uy - ucy);
      if (ax > halfW || ay > halfH) continue;
      int qx = max(0, ax - inW);
      int qy = max(0, ay - inH);
      int d2 = qx * qx + qy * qy;
      if (d2 > r2) continue;
      bool onEdge = (ax >= halfW) || (ay >= halfH) || ((qx > 0 || qy > 0) && d2 >= rIn2);
      fbPixels[sy * SCREEN_W + sx] = onEdge ? borderCol : fillCol;
    }
  }
}

static void drawRotCenteredText(int ucx, int ucy, const char *txt, uint16_t col) {
  int len = (int)strlen(txt);
  if (len <= 0) return;
  if (len > 24) len = 24;
  int tw = len * 6 - 1;
  hudTxtCanvas.fillScreen(0);
  hudTxtCanvas.setTextSize(1);
  hudTxtCanvas.setTextColor(1);
  hudTxtCanvas.setCursor(0, 1);
  for (int i = 0; i < len; ++i) hudTxtCanvas.write((uint8_t)txt[i]);

  int halfW = (tw + 1) / 2;
  int sx0, sy0, sx1, sy1, sx2, sy2, sx3, sy3;
  rotForward(ucx - halfW - 1, ucy - 5, &sx0, &sy0);
  rotForward(ucx + halfW + 1, ucy - 5, &sx1, &sy1);
  rotForward(ucx - halfW - 1, ucy + 5, &sx2, &sy2);
  rotForward(ucx + halfW + 1, ucy + 5, &sx3, &sy3);

  int minX = max(0, min(min(sx0, sx1), min(sx2, sx3)) - 1);
  int maxX = min(SCREEN_W - 1, max(max(sx0, sx1), max(sx2, sx3)) + 1);
  int minY = max(0, min(min(sy0, sy1), min(sy2, sy3)) - 1);
  int maxY = min(SCREEN_H - 1, max(max(sy0, sy1), max(sy2, sy3)) + 1);

  int leftU = ucx - tw / 2;
  int topU = ucy - 4;
  for (int sy = minY; sy <= maxY; ++sy) {
    int dy = sy - 120;
    for (int sx = minX; sx <= maxX; ++sx) {
      int dx = sx - 120;
      if ((dx * dx + dy * dy) > (116 * 116)) continue;
      int ux = 120 + (int)((dx * rotCosQ12 - dy * rotSinQ12 + 2048) >> 12);
      int uy = 120 + (int)((dx * rotSinQ12 + dy * rotCosQ12 + 2048) >> 12);
      int cx = ux - leftU;
      int cy = uy - topU;
      if ((uint16_t)cx < (uint16_t)tw && (uint16_t)cy < 9u) {
        if (hudTxtCanvas.getPixel((int16_t)cx, (int16_t)cy)) {
          fbPixels[sy * SCREEN_W + sx] = col;
        }
      }
    }
  }
}

static void drawHudOverlay() {
  k_mutex_lock(&stateMutex, K_FOREVER);
  int autoM = hudAutoMode;
  int camOk = hudCamOk;
  int btOk = hudBtOk;
  char cmdStr[14], yoloStr[28], msgStr[28];
  snprintf(cmdStr, sizeof(cmdStr), "%s", hudCmd);
  snprintf(yoloStr, sizeof(yoloStr), "%s", hudYolo);
  snprintf(msgStr, sizeof(msgStr), "%s", hudCustomMsg);
  float jx = joy.x;
  float jy = joy.y;
  bool sw = joy.swDown;
  k_mutex_unlock(&stateMutex);

  updateAlignTransform();

  uint16_t ringCol = sw ? C_RED : ((autoM == 3) ? C_AMBER : (autoM ? C_GREEN : C_CYAN));
  if (!sw && !camOk && !btOk) ringCol = C_AMBER;
  fb.drawCircle(120, 120, 119, ringCol);
  fb.drawCircle(120, 120, 118, ringCol);

  // Cardinal horizon ticks rotated to physical box alignment
  static const int8_t dirs[4][2] = {{0, -1}, {1, 0}, {0, 1}, {-1, 0}};
  for (int i = 0; i < 4; ++i) {
    int ax0, ay0, ax1, ay1;
    rotForward(120 + dirs[i][0] * 112, 120 + dirs[i][1] * 112, &ax0, &ay0);
    rotForward(120 + dirs[i][0] * 117, 120 + dirs[i][1] * 117, &ax1, &ay1);
    fb.drawLine(ax0, ay0, ax1, ay1, ringCol);
  }

  if (autoM == 0 || autoM == 2) {
    // MANUAL (0): live camera video + crosshair | AUTOPILOT (2): live MiDaS depth heatmap
    if (autoM == 0) {
      int hx0, hy0, hx1, hy1, vx0, vy0, vx1, vy1;
      rotForward(112, 120, &hx0, &hy0); rotForward(117, 120, &hx1, &hy1);
      fb.drawLine(hx0, hy0, hx1, hy1, ringCol);
      rotForward(123, 120, &hx0, &hy0); rotForward(128, 120, &hx1, &hy1);
      fb.drawLine(hx0, hy0, hx1, hy1, ringCol);
      rotForward(120, 112, &vx0, &vy0); rotForward(120, 117, &vx1, &vy1);
      fb.drawLine(vx0, vy0, vx1, vy1, ringCol);
      rotForward(120, 123, &vx0, &vy0); rotForward(120, 128, &vx1, &vy1);
      fb.drawLine(vx0, vy0, vx1, vy1, ringCol);
    }

    drawRotCapsulePill(120, 23, 118, 15, 7, C_PANEL, ringCol);
    char topBuf[28];
    snprintf(topBuf, sizeof(topBuf), "%s %s %luF",
             (autoM == 2) ? "MIDAS" : "MAN", cmdStr, tftFpsX10 / 10UL);
    drawRotCenteredText(120, 23, topBuf, C_WHITE);

    if (yoloStr[0]) {
      drawRotCapsulePill(120, 39, 132, 13, 6, C_BG, C_BORDER);
      drawRotCenteredText(120, 39, yoloStr, (autoM == 2) ? C_GREEN : C_CYAN);
    }

    if (msgStr[0]) {
      drawRotCapsulePill(120, 178, 152, 16, 8, C_PANEL, C_YELLOW);
      drawRotCenteredText(120, 178, msgStr, C_YELLOW);
    }
  } else {
    // AUTONOMOUS / YOLO / ROUTE MODE: no camera output on OLED, rich telemetry card
    fb.drawCircle(120, 120, 108, C_BORDER);
    static const char *AUTO_NAMES[4] = {"MANUAL", "YOLO TRACK", "AUTOPILOT", "ROUTE NAV"};
    const char *modeName = AUTO_NAMES[(autoM >= 0 && autoM <= 3) ? autoM : 2];

    drawRotCapsulePill(120, 34, 116, 17, 8, C_PANEL, ringCol);
    drawRotCenteredText(120, 34, modeName, C_WHITE);

    drawRotCapsulePill(120, 74, 148, 26, 12, C_PANEL, ringCol);
    char cmdLine[22];
    snprintf(cmdLine, sizeof(cmdLine), "DRIVE: %s", cmdStr);
    drawRotCenteredText(120, 74, cmdLine, sw ? C_RED : ringCol);

    drawRotCapsulePill(120, 106, 168, 15, 7, C_BG, C_BORDER);
    drawRotCenteredText(120, 106, "CAM FEED: MANUAL ONLY", C_SILVER);

    if (yoloStr[0]) {
      drawRotCapsulePill(120, 134, 168, 17, 8, C_PANEL, C_CYAN);
      drawRotCenteredText(120, 134, yoloStr, C_CYAN);
    }

    if (msgStr[0]) {
      drawRotCapsulePill(120, 164, 168, 18, 9, C_PANEL, C_YELLOW);
      drawRotCenteredText(120, 164, msgStr, C_YELLOW);
    } else {
      drawRotCapsulePill(120, 164, 144, 15, 7, C_BG, C_BORDER);
      drawRotCenteredText(120, 164, "D3 BTN: ASK AI", C_SILVER);
    }
  }

  // Bottom capsule cockpit dock (128x24, radius 12 -> zero corner clipping!)
  drawRotCapsulePill(120, 203, 128, 24, 12, C_PANEL, C_BORDER);

  int jcx, jcy, jdx, jdy;
  rotForward(73, 203, &jcx, &jcy);
  fb.fillCircle(jcx, jcy, 8, C_BLACK);
  fb.drawCircle(jcx, jcy, 8, C_BORDER);
  rotForward(73 + (int)(jx * 5.0f), 203 + (int)(-jy * 5.0f), &jdx, &jdy);
  fb.fillCircle(jdx, jdy, 3, sw ? C_RED : C_GREEN);

  char linkBuf[20];
  snprintf(linkBuf, sizeof(linkBuf), "CAM:%s BT:%s", camOk ? "OK" : "--", btOk ? "OK" : "--");
  drawRotCenteredText(132, 198, linkBuf, (camOk && btOk) ? C_GREEN : C_YELLOW);
  drawRotCenteredText(132, 208, autoM ? "HOLD SW:MAN D3:MSG" : "SW:STP HOLD:AUTO", C_SILVER);
}

// ============================================================================
// ONBOARD LED MATRIX + RGB LED
// ============================================================================
static uint8_t matFrame[96];

static void updateOnboardIndicators(unsigned long nowMs) {
  static unsigned long lastLedMs = 0;
  if (nowMs - lastLedMs < 110UL) return;
  lastLedMs = nowMs;

  if (joy.swDown) {
    digitalWrite(LED4_R, LOW); digitalWrite(LED4_G, HIGH); digitalWrite(LED4_B, HIGH);
  } else if (hudAutoMode) {
    digitalWrite(LED4_R, HIGH); digitalWrite(LED4_G, LOW); digitalWrite(LED4_B, HIGH);
  } else {
    digitalWrite(LED4_R, HIGH); digitalWrite(LED4_G, HIGH); digitalWrite(LED4_B, LOW);
  }

  memset(matFrame, 0, sizeof(matFrame));
  int jx = constrain(6 + (int)(joy.x * 4.5f), 0, 11);
  int jy = constrain(4 + (int)(-joy.y * 3.0f), 0, 7);
  matFrame[jy * 12 + jx] = 7;
  if (hudAutoMode) matFrame[0] = matFrame[11] = 6;
  matrix.draw(matFrame);
}

// ============================================================================
// ROUTER BRIDGE RPC HANDLERS
// ============================================================================
bool rpc_pal(int chunk, std::vector<uint8_t> data) {
  if (chunk < 0 || chunk >= 4 || data.size() != 128) return false;
  k_mutex_lock(&stateMutex, K_FOREVER);
  uint16_t *dst = &stagingPal565[chunk * 64];
  for (int i = 0; i < 64; ++i) {
    dst[i] = (uint16_t)data[i * 2] | ((uint16_t)data[i * 2 + 1] << 8);
  }
  stagingPalDirty = true;
  k_mutex_unlock(&stateMutex);
  return true;
}

bool rpc_chunk(int offset, std::vector<uint8_t> data) {
  size_t len = data.size();
  if (offset < 0 || len == 0 || (size_t)offset + len > COMP_BUF_MAX) return false;
  k_mutex_lock(&stateMutex, K_FOREVER);
  if (offset == 0) rxByteCount = 0;
  memcpy(&rxCompBuf[offset], data.data(), len);
  rxByteCount += (uint32_t)len;
  k_mutex_unlock(&stateMutex);
  return true;
}

MsgPack::str_t rpc_exec(int seq, int totalLen, int modeFlags) {
  unsigned long wt0 = millis();
  while (workPending && (millis() - wt0) < 160UL) k_msleep(1);

  k_mutex_lock(&stateMutex, K_FOREVER);
  bool exact = (totalLen > 0 && totalLen <= COMP_BUF_MAX && rxByteCount == (uint32_t)totalLen);
  rxByteCount = 0;
  if (exact) {
    memcpy(workCompBuf, rxCompBuf, (size_t)totalLen);
    workLen = (uint32_t)totalLen;
    workFlags = modeFlags;
    workSeq = (uint32_t)seq;
    workPending = true;
    totalFramesRx++;
  } else {
    badFramesRx++;
  }
  k_mutex_unlock(&stateMutex);
  return formatJoyCsv();
}

MsgPack::str_t rpc_joy_poll() { return formatJoyCsv(); }

bool rpc_joy_act(int action) {
  k_mutex_lock(&stateMutex, K_FOREVER);
  pendingJoyAct = action;
  k_mutex_unlock(&stateMutex);
  return true;
}

bool rpc_hud(int autoMode, int camOk, int btOk, MsgPack::str_t cmdTxt, MsgPack::str_t yoloTxt) {
  k_mutex_lock(&stateMutex, K_FOREVER);
  hudAutoMode = (autoMode < 0) ? 0 : ((autoMode > 3) ? 3 : autoMode);
  hudCamOk = camOk ? 1 : 0;
  hudBtOk = btOk ? 1 : 0;
  snprintf(hudCmd, sizeof(hudCmd), "%s", cmdTxt.c_str());
  snprintf(hudYolo, sizeof(hudYolo), "%s", yoloTxt.c_str());
  hudDirty = true;
  k_mutex_unlock(&stateMutex);
  return true;
}

bool rpc_align(int alignDeg) {
  k_mutex_lock(&stateMutex, K_FOREVER);
  hudAlignDeg = alignDeg;
  hudDirty = true;
  k_mutex_unlock(&stateMutex);
  return true;
}

bool rpc_msg(MsgPack::str_t msgTxt) {
  k_mutex_lock(&stateMutex, K_FOREVER);
  snprintf(hudCustomMsg, sizeof(hudCustomMsg), "%s", msgTxt.c_str());
  hudDirty = true;
  k_mutex_unlock(&stateMutex);
  return true;
}

// ============================================================================
// SETUP & LOOP
// ============================================================================
static unsigned long lastUiRefreshMs = 0;

void setup() {
  k_mutex_init(&stateMutex);
  initFallbackPalette();
  memset(curIdx, 0, sizeof(curIdx));

  pinMode(LED4_R, OUTPUT);
  pinMode(LED4_G, OUTPUT);
  pinMode(LED4_B, OUTPUT);
  digitalWrite(LED4_R, HIGH);
  digitalWrite(LED4_G, HIGH);
  digitalWrite(LED4_B, HIGH);

  matrix.begin();
  matrix.setGrayscaleBits(3);

  pinMode(JOY_SW, INPUT_PULLUP);
  pinMode(MSG_BTN_PIN, INPUT_PULLUP);
  msgBtnStable = (digitalRead(MSG_BTN_PIN) == LOW);
  msgBtnLastRaw = msgBtnStable;
  analogReadResolution(12);
  calibrateJoystickCenter();

  tft.begin(40000000);
  tft.setRotation(2);
  tft.fillScreen(C_BLACK);
  initTileCircleMask();

  renderVideoToFb();
  drawHudOverlay();
  flushCircularDirtyTiles();

  Serial.begin(115200);
  Bridge.begin();
  Bridge.provide("p", rpc_pal);
  Bridge.provide("c", rpc_chunk);
  Bridge.provide("x", rpc_exec);
  Bridge.provide("joy_poll", rpc_joy_poll);
  Bridge.provide("joy_act", rpc_joy_act);
  Bridge.provide("hud", rpc_hud);
  Bridge.provide("align", rpc_align);
  Bridge.provide("msg", rpc_msg);

  fpsWindowStartMs = millis();
  lastUiRefreshMs = millis();
}

void loop() {
  unsigned long nowMs = millis();

  int jAct = -1;
  k_mutex_lock(&stateMutex, K_FOREVER);
  if (pendingJoyAct >= 0) {
    jAct = pendingJoyAct;
    pendingJoyAct = -1;
  }
  k_mutex_unlock(&stateMutex);

  if (jAct == 0) calibrateJoystickCenter();
  else if (jAct == 1) joy.flipX = !joy.flipX;
  else if (jAct == 2) joy.flipY = !joy.flipY;
  else if (jAct == 3) joy.swapXY = !joy.swapXY;

  updateJoystick(nowMs);

  // Physical D3 AI button (D3 -> GND): triggers Rover LLM and displays reply on TFT
  if (pollMsgButtonEdge(nowMs)) {
    k_mutex_lock(&stateMutex, K_FOREVER);
    snprintf(hudCustomMsg, sizeof(hudCustomMsg), "AI: THINKING...");
    hudDirty = true;
    k_mutex_unlock(&stateMutex);
    Bridge.notify("on_d3_ai", 1);
  }

  // Long hold >= 650ms toggles AUTO (YOLO tracking) <-> MANUAL
  if (joy.swDown && !joy.holdConsumed && (nowMs - joy.swPressStartMs) >= 650UL) {
    joy.holdConsumed = true;
    k_mutex_lock(&stateMutex, K_FOREVER);
    hudAutoMode = hudAutoMode ? 0 : 2; // Long hold toggles MANUAL <-> FULL AUTOPILOT NAV
    int nextAuto = hudAutoMode;
    hudDirty = true;
    k_mutex_unlock(&stateMutex);
    Bridge.notify("on_mode_toggle", nextAuto);
  }

  // Short click -> immediate E-STOP
  if (joy.swClickEvent) {
    Bridge.notify("on_sw_click", joy.rawX, joy.rawY);
    hudDirty = true;
  }
  if (joy.swPressed || joy.swReleased) {
    Bridge.notify("on_joy_edge", joy.swDown ? 1 : 0, joy.rawX, joy.rawY);
    hudDirty = true;
  }

  bool doWork = workPending;
  bool palChanged = stagingPalDirty;
  bool updatedVideo = false;

  if (doWork) {
    unsigned long inLen = (unsigned long)workLen;
    int wFlags = workFlags;
    bool lowDetail = (wFlags & MODE_LOW_HALF) != 0;
    bool isXor = (wFlags & MODE_XOR) != 0;
    bool isInterlace = (wFlags & MODE_INTERLACE) != 0;
    int fieldOffset = (wFlags & MODE_ODD_FIELD) ? 1 : 0;
    int rowsExpected = isInterlace ? (VID_H / 2) : VID_H;
    unsigned long expectedOut = (unsigned long)((lowDetail ? VID_W_LO : VID_W) * rowsExpected);
    unsigned long outLen = expectedOut;

    int err = puff(decompBuf, &outLen, workCompBuf, &inLen);
    workPending = false;
    hasAnyFrame = true;

    if (err == 0 && outLen == expectedOut) {
      int rStep = isInterlace ? 2 : 1;
      int rStart = isInterlace ? fieldOffset : 0;
      int srcRow = 0;

      if (lowDetail) {
        for (int r = rStart; r < VID_H; r += rStep, ++srcRow) {
          const uint8_t *src = &decompBuf[srcRow * VID_W_LO];
          uint8_t *dst = &curIdx[r * VID_W];
          if (isXor) {
            for (int c = 0; c < VID_W_LO; ++c) {
              uint8_t nv = dst[c * 2] ^ src[c];
              dst[c * 2] = nv;
              dst[c * 2 + 1] = nv;
            }
          } else {
            for (int c = 0; c < VID_W_LO; ++c) {
              uint8_t val = src[c];
              dst[c * 2] = val;
              dst[c * 2 + 1] = val;
            }
          }
        }
      } else {
        for (int r = rStart; r < VID_H; r += rStep, ++srcRow) {
          const uint8_t *src = &decompBuf[srcRow * VID_W];
          uint8_t *dst = &curIdx[r * VID_W];
          if (isXor) {
            for (int c = 0; c < VID_W; ++c) dst[c] ^= src[c];
          } else {
            memcpy(dst, src, VID_W);
          }
        }
      }
      updatedVideo = true;
    } else {
      k_mutex_lock(&stateMutex, K_FOREVER);
      badFramesRx++;
      k_mutex_unlock(&stateMutex);
    }
  }

  if (palChanged) {
    k_mutex_lock(&stateMutex, K_FOREVER);
    memcpy(localPal565, stagingPal565, sizeof(localPal565));
    stagingPalDirty = false;
    k_mutex_unlock(&stateMutex);
    updatedVideo = true;
  }

  if (updatedVideo || hudDirty || hasPendingTiles || (nowMs - lastUiRefreshMs) >= 180UL) {
    if (updatedVideo || hudDirty || !hasPendingTiles) {
      renderVideoToFb();
      drawHudOverlay();
    }
    lastFlushMs = flushCircularDirtyTiles();
    hudDirty = false;
    lastUiRefreshMs = nowMs;

    if (updatedVideo) {
      tftFramesInWindow++;
      if (nowMs - fpsWindowStartMs >= 1000UL) {
        unsigned long elapsed = nowMs - fpsWindowStartMs;
        tftFpsX10 = (tftFramesInWindow * 10000UL) / (elapsed > 0 ? elapsed : 1UL);
        tftFramesInWindow = 0;
        fpsWindowStartMs = nowMs;
      }
    }
  }

  updateOnboardIndicators(nowMs);
  delay(1);
}
