# UNO Q UFO YOLO & Bluetooth Car Controller (`uno-q-ufo-yolo-bt`)

Unified FPV + YOLO + Bluetooth Robot Car controller tailored to your UNO Q hardware setup:
- **Camera**: RC UFO RTSP UDP (`rtsp://192.168.1.1:7070/webcam`) via FFmpeg (with OpenCV fallback), rotated **270°** by default before AI detection and TFT rendering (`0°/90°/180°/270°` live selectable).
- **Smooth TFT Video (`240×240` GC9A01A @ `40 MHz` SPI, Manual Mode Only)**: Native-FPS RTSP capture via FFmpeg (`mjpeg pipe` + `st_mtime_ns` zero-lag pickup), 3-zone temporal noise-gate + EMA transition filter, Ordered `4×4` Bayer dithering onto a `6×7×6` perceptual RGB565 LUT, vectorized single-frame `120×120` XOR/3-tier DEFLATE streaming, on-MCU `avg565` bilinear `2× -> 240×240` upscaling, `8×8` circular dirty tiles with checkerboard catchup, and SRAM-composited HUD (video renders only when in `MANUAL` mode; Autonomous modes show a centered telemetry screen).
- **Handheld Enclosure Calibration**: `0°` flat-aligned capsule cockpit HUD & pre-aligned TFT video (rotated `+45°` CW from `-48°`, live `-90°..+45°` selectable with zero bezel clipping), inverted `Y` joystick axis (`flipY = false`), IPS contrast/saturation boost, and a `D3` physical button to cycle status messages on the round display.
- **24/7 YOLO & MiDaS All-Room Navigation Automation**: Continuous `arduino:object_detection` (`0.28` threshold) fused with real neural **MiDaS v2.1 small** (`models/midas_v21_small_256.onnx`, `OpenCV DNN NEON` 5-sector adaptive floor/corridor clearance & blank-wall trap detector + tunable sensitivity/escape hysteresis) for autonomous navigation in any room/corridor/outdoor space, plus **Route Patrol Sequencer** (`Square`, `Wide Perimeter`, `Plant Scout`, `360° YOLO Scan`, `Sweep`, `Slalom`, pause/resume, live waypoint reordering, and `/depth` live heatmap).
- **Bluetooth `AFMotor.h` Car Link**: Native Linux Bluetooth SPP (`AF_BLUETOOTH` RFCOMM, `9600` baud) with automated interactive PTY `PIN 1234` pairing and auto-connect for `HC-05` (`"HC-05"` / `"Hc-05 1234"`), plus `/dev/ttyUSB*` serial fallback sending `'F'`, `'B'`, `'L'`, `'R'`, `'S'` with keepalive and deadman E-STOP (`SW short-click`).

## Exact Wiring
| Component | Pin | UNO Q Header |
|---|---|---|
| GC9A01A CS | D10 | `D10` |
| GC9A01A DC | D8 | `D8` |
| GC9A01A RST | D9 | `D9` |
| GC9A01A SCL | D13 | `D13` |
| GC9A01A SDA | D11 | `D11` |
| Joystick VRx | A0 | `A0` |
| Joystick VRy | A1 | `A1` |
| Joystick SW | D2 | `D2` (`INPUT_PULLUP`) |
| OLED Msg Button | D3 | `D3` <-> Push Button <-> `GND` (`INPUT_PULLUP`) |

## ESP32 Environment & Soil Node (`esp32_dht11_soil_node/esp32_dht11_soil_node.ino`)
Wire DHT11 + HW-103 to **3.3V** on an ESP32 (powering HW-103 from 5V can exceed ESP32's 3.3V ADC limit):
| Sensor Pin | ESP32 GPIO | Notes |
|---|---|---|
| DHT11 VCC / GND | `3V3` / `GND` | Add 10k pull-up if using bare 4-pin DHT11 |
| DHT11 DATA | `GPIO 4` | Safe digital GPIO |
| HW-103 VCC / GND | `3V3` / `GND` | **Must be 3.3V** |
| HW-103 AO | `GPIO 34` | **ADC1** channel (works alongside Wi-Fi!) |
| Message Button *(opt)* | `GPIO 27` | `GPIO 27` <-> Push Button <-> `GND` (`INPUT_PULLUP`) |

Telemetry links into `uno-q-ufo-yolo-bt` strictly over **Bluetooth BLE (`0x4553` Manufacturer Data + GATT JSON service, zero Wi-Fi)**, with optional USB Serial (`115200` baud) bench calibration (`CAL_DRY` / `CAL_WET`). Live telemetry and plant/soil scans can also be queried anytime via the onboard **Local Rover LLM (`arduino:llm Qwen3.5-0.8B-Q4_0` + Host Ollama fallback)**.
