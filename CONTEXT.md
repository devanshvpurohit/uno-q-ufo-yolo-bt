# Project Context — `uno-q-ufo-yolo-bt`

> **Arduino UNO Q (`4066658686`)** autonomous rover, FPV controller, plant health AI, BLE sensor hub, and local LLM advisor.
> **Board path:** `/home/arduino/ArduinoApps/uno-q-ufo-yolo-bt`
> **Local path:** `/Users/devanshvpurohit/uno-q-ufo-yolo-bt`
> **Web Dashboard:** `http://localhost:7000` (or `http://192.168.1.101:7000` on `WIFI-UFO-142a46`)

---

## 1. Architecture Overview

| Domain | Runs On | Responsibility |
|---|---|---|
| **MCU Firmware** | STM32U585 (`sketch/sketch.ino`) | `240×240` GC9A01A round display @ `40 MHz` SPI, 3-axis HW-504 joystick (`A0`/`A1`/`D2`), `D3` message button, Router Bridge RPC (`p`, `c`, `x`, `joy_poll`, `joy_act`, `hud`, `align`, `msg`) |
| **Host Agent** | UNO Q Linux (`unoq-ufo-car-agent.service`) | `host_agent/car_host_agent.py`: FFmpeg RTSP UDP camera receiver, `HC-05` Bluetooth SPP AFMotor drive (`9600` baud), **MiDaS v2.1 small** depth estimator, **53-class ONNX Plant Health AI**, **ESP32 BLE (`0x4553`)** sensor receiver, and Ollama (`127.0.0.1:11434`) fallback |
| **App Container** | Docker (`arduino-app-cli`) | `python/main.py`: FastAPI/Socket.IO WebUI (`:7000`), `arduino:object_detection` (`ei-obj-detection-runner:1337`), `arduino:llm` (`llamacpp:Qwen3.5-0.8B-Q4_0`), TFT frame encoder (`120×120` Bayer/XOR/DEFLATE), Autonomous Navigation & Route Sequencer |
| **Sensor Node** | ESP32 (`esp32_dht11_soil_node.ino`) | **Bluetooth BLE-only** (zero Wi-Fi) DHT11 + HW-103 soil moisture node broadcasting `0x4553` Manufacturer Data beacon + GATT Read JSON service + USB Serial (`115200` baud) bench calibration |

---

## 2. File Map

- [app.yaml](app.yaml) — Bricks: `arduino:web_ui`, `arduino:object_detection`, `arduino:llm` (`llamacpp:Qwen3.5-0.8B-Q4_0`, `LLAMA_ARG_CTX_SIZE: "2048"`).
- [sketch/sketch.ino](sketch/sketch.ino) — STM32U585 sketch (`143216` B flash `18%`, `228488` B RAM `87%`). Includes `puff.c`/`puff.h` decompressor and `sketch.yaml`.
- [python/main.py](python/main.py) — Main app service (`UfoYoloCarService`), WebUI API routes, navigation engine, TFT video/HUD pusher, and Rover LLM advisor.
- [host_agent/car_host_agent.py](host_agent/car_host_agent.py) — Linux host daemon managed by `unoq-ufo-car-agent.service` (Unix socket `data/host_cmd.sock`, status `data/host_status.json`).
- [esp32_dht11_soil_node/esp32_dht11_soil_node.ino](esp32_dht11_soil_node/esp32_dht11_soil_node.ino) — **BLE-only** ESP32 firmware (no Wi-Fi headers/code). **Must be flashed from Arduino IDE** (not compiled/flashed via UNO Q ADB).
- [assets/index.html](assets/index.html), [assets/style.css](assets/style.css), [assets/app.js](assets/app.js) — Multi-screen dashboard (`1. Robot Cockpit`, `2. Vision AI`, `3. Navigation`, `4. Agriculture`, `5. Sensor Hub`, `6. System Diagnostics`, `All Panels`).
- `models/` — `midas_v21_small_256.onnx`, `frey_yolo11n_416.onnx` (30 classes), `agrivision_yolo12n_416.onnx` (23 classes), `plant_classes.json` (53 classes across 11 crops + HSV foliage fallback).
- [tests/test_app.py](tests/test_app.py) — 13 unit tests (`python3 tests/test_app.py -v`).

---

## 3. Exact Hardware Wiring

### UNO Q (STM32U585 Header — 3.3V Logic)
| Component | Pin | UNO Q Header |
|---|---|---|
| GC9A01A CS / DC / RST | `CS` / `DC` / `RST` | `D10` / `D8` / `D9` |
| GC9A01A SCL / SDA | `SCL` / `SDA` | `D13` / `D11` |
| Joystick VRx / VRy / SW | `VRx` / `VRy` / `SW` | `A0` / `A1` / `D2` (`INPUT_PULLUP`) |
| OLED Message Button | Push button | `D3` <-> `GND` (`INPUT_PULLUP`) |

### ESP32 BLE Sensor Node (3.3V Logic Only)
| Sensor | Pin | ESP32 GPIO | Notes |
|---|---|---|---|
| DHT11 | `VCC`/`GND`/`DATA` | `3V3` / `GND` / `GPIO 4` | Add 10k pull-up if bare 4-pin module |
| HW-103 Soil | `VCC`/`GND`/`AO` | `3V3` / `GND` / `GPIO 34` | **Power from 3.3V only, never 5V** |
| Optional Button | Push button | `GPIO 27` <-> `GND` | Increments BLE `btn_msg` counter |

---

## 4. Key Behaviors & Decisions

1. **Round OLED (`GC9A01A`) Video Gate:**
   - Camera video streams and renders **only when `drive_mode == "manual"` (`hudAutoMode == 0`)**.
   - In `YOLO`, `AUTOPILOT`, and `ROUTE` modes, `_tft_loop` skips Bayer/DEFLATE frame transfers and the MCU draws a centered autonomous telemetry/status card (`CAM FEED: MANUAL ONLY`). Returning to `manual` triggers a fresh keyframe.
2. **`D3` Physical Button Message:**
   - Pressing `D3` cycles `D3_PRESETS` (`""`, `"FIELD OK - READY"`, `"PLANT SCAN ACTIVE"`, `"HOLD SW: AUTO NAV"`, `"CHECK SOIL & TEMP"`, `"RETURN TO BASE"`) on the round OLED and notifies Python via `on_d3_msg`.
   - Custom messages (up to 26 chars) can also be set/cleared via `POST /api/tft/message`.
3. **FREY Similarity Check Removed, General LLM Kept:**
   - `data/frey_reference.json`, `evaluate_frey_similarity`, and `/api/frey*` are completely removed.
   - `arduino:llm` (`Qwen3.5-0.8B-Q4_0`) + host Ollama fallback remain active as the general **Rover AI Advisor** (`POST /api/llm/ask`) answering questions from live telemetry.
   - Note: `frey_yolo11n_416.onnx` is still kept internally under `plant_pack="frey"` (labeled `Crop Health Pack A (30)` in the UI).
4. **ESP32 Bluetooth BLE-Only:**
   - Broadcasts 12-byte Manufacturer Data (`Company ID 0x4553`, magic `0xA1`) + GATT Read service `45530001-0000-1000-8000-00805f9b34fb` (characteristic `45530002-...`).
   - BLE passive scanning on `hci0` coexists with `HC-05` Classic RFCOMM (`20:25:08:00:CC:A7`, PIN `1234`, `~0.1–0.2 ms` latency).
5. **RC UFO RTSP Camera (`rtsp://192.168.1.1:7070/webcam`):**
   - Single camera (`track0` only, MJPEG `240×320` rotated `270°` -> `320×240`).
   - Accepts **only 1 active UDP RTSP client** at a time (TCP transport returns `461 Unsupported Transport`).
   - Needs UDP wake packet `b"\x06\x01"` to `192.168.1.1:7099` before connecting.
   - `RtspFfmpegReceiver` uses `-analyzeduration 2500000 -probesize 500000`, `6.5s`/`7.0s` stall watchdogs, graceful `proc.terminate()` (`0.8s` wait before `kill()`) so FFmpeg sends RTSP `TEARDOWN`, and `2.0s` reconnect backoff.
6. **Enhanced Navigation & Route Sequencer:**
   - Modes: `manual`, `yolo`, `autopilot`, `route`.
   - Presets: `square`, `perimeter`, `plant_scout`, `scan360`, `sweep`, `slalom`.
   - Supports route pause/resume (`POST /api/nav/pause`), waypoint reorder (`▲`/`▼`), leg duration tweaks (`±0.2s`), live progress bar, alternating left/right stall escape, and tunable `avoid_thresh` (`0.45–0.88`), `roam_mode` (`roam` / `hold`), and `unstick_sec` (`0.8–3.0s`) via `POST /api/nav/config`.

---

## 5. HTTP API Endpoints (`:7000`)

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/video`, `/api/stream` | Live rotated MJPEG stream (exits cleanly on shutdown) |
| `GET` | `/depth` | Live MiDaS heatmap MJPEG stream (exits cleanly on shutdown) |
| `GET` | `/plant_snap` | Latest annotated plant scan JPEG |
| `GET` | `/status`, `/api/state` | Summary / full live JSON telemetry |
| `POST` | `/api/config` | Camera rotation, RTSP URL, TFT align/fit/dither, YOLO/MiDaS toggles |
| `POST` | `/api/mode`, `/api/nav/mode` | Switch `manual` / `yolo` / `autopilot` / `route` |
| `POST` | `/api/nav/route`, `/api/nav/pause`, `/api/nav/config`, `/api/nav/record` | Route planner, presets, pause/resume, tuning, joystick recorder |
| `POST` | `/api/car/command` | Manual drive (`forward`, `backward`, `left`, `right`, `stop`) |
| `POST` | `/api/bt/scan`, `/api/bt/connect`, `/api/bt/disconnect` | `HC-05` Bluetooth SPP control |
| `POST` | `/api/joy` | Joystick calibration (`zero`, `flip_x`, `flip_y`, `swap_xy`) |
| `POST` | `/api/tft/message` | Set or clear custom round OLED banner message |
| `GET`/`POST` | `/api/sensors`, `/api/sensors/config` | ESP32 BLE telemetry & dry/wet ADC calibration |
| `GET`/`POST` | `/api/plant`, `/api/plant/scan`, `/api/plant/config`, `/api/plant/clear` | 53-class ONNX plant classification (`GOOD` / `BAD` / `NO_PLANT`) |
| `GET`/`POST` | `/api/llm`, `/api/llm/ask` | Local `Qwen3.5-0.8B-Q4_0` Rover AI advisor (with Ollama/telemetry fallback) |

---

## 6. Operations & Known Notes

- **Restarting the app:** Always use:
  ```bash
  arduino-app-cli app stop user:uno-q-ufo-yolo-bt && arduino-app-cli app start user:uno-q-ufo-yolo-bt
  ```
- **Restarting host agent:**
  ```bash
  XDG_RUNTIME_DIR=/run/user/1000 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus systemctl --user restart unoq-ufo-car-agent.service
  ```
- **Local checks:**
  ```bash
  python3 tests/test_app.py -v
  node --check assets/app.js
  ```
- **Latest verified live state:**
  - 13/13 unit tests passing, `node --check` passing.
  - All 3 containers healthy (`llamacpp-models-runner`, `ei-obj-detection-runner`, `main`) with clean MJPEG & `SIGTERM` shutdown handling.
  - `wlan0` on `WIFI-UFO-142a46` (`-41 dBm`, `Power save: on` — disabling requires root), live camera `CONNECTED` (`stream_active: true`), `HC-05` `CONNECTED`, `sensors_online: true`, `Qwen3.5-0.8B-Q4_0` responding `READY`.
  - STM32U585 RAM usage is **`87%` (`228488 / 262144` bytes)** — keep any new globals in `sketch/sketch.ino` minimal.
