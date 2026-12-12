# Complete Guide to the Smart Rover Project (`uno-q-ufo-yolo-bt`)

## 1. What This Project Is

This is a **wireless, AI-powered smart rover and precision-agriculture assistant** built around an **Arduino UNO Q**.

It brings together **five normally separate projects** into one coordinated system:
1. A **live FPV camera controller** with a handheld joystick and round screen.
2. A **Bluetooth-controlled 4-wheel robot car**.
3. An **autonomous navigation & obstacle-avoidance system** that can explore rooms and run saved routes.
4. A **plant health AI & wireless climate/soil station** for checking crops and growing conditions.
5. An **onboard AI assistant (local LLM)** that understands the robot's live state and answers questions in plain English.

Everything is controlled from **either** the physical handheld box (joystick, button, round screen) **or** a modern multi-screen web dashboard you can open on a laptop or phone (`http://192.168.1.101:7000`, or `http://localhost:7000` on the board itself).

---

## 2. The Hardware Pieces & What Each One Does

### A. The Brain: Arduino UNO Q
The UNO Q is actually **two chips working together**:
- **The Linux processor (main brain):** Connects to the Wi-Fi camera, pairs with Bluetooth devices, runs all the AI models (object detection, depth estimation, plant health, and the language model), hosts the web dashboard, and plans autonomous driving.
- **The STM32 microcontroller (real-time hardware controller):** Directly wired to your joystick, round display, and push button so physical controls stay responsive and snappy.

### B. The Handheld Controller Box
Wired directly to the UNO Q:
- **Round `240×240` color display (`GC9A01A`):** Shows smooth live camera video when you drive manually, and switches to a clean autonomous dashboard card when the car drives itself.
- **3-Axis Joystick (`HW-504`):**
  - Move stick → Drive the car forward, backward, left, or right.
  - **Short click** → Instant emergency stop (`E-STOP`).
  - **Long hold (~0.65s+)** → Toggles between `MANUAL` mode and `AUTO-PILOT`.
- **Side Push Button (`D3`):** Cycles preset status messages directly on the round screen (for example: *FIELD OK - READY*, *PLANT SCAN ACTIVE*, *CHECK SOIL & TEMP*, *RETURN TO BASE*).

### C. The Robot Car
- A 4-motor chassis using an Arduino motor shield (`AFMotor.h`) and an **`HC-05` Bluetooth Classic** module (`9600` baud, PIN `1234`).
- It receives simple one-letter drive commands wirelessly from the UNO Q:
  - `F` = Forward
  - `B` = Backward
  - `L` = Left
  - `R` = Right
  - `S` = Stop
- It includes a **deadman safety stop**: if driving commands stop arriving for more than ~0.75 seconds, the car automatically stops so it can't run away.

### D. The Camera: RC UFO Wi-Fi Module
- The UNO Q connects over Wi-Fi to the camera's access point (`WIFI-UFO-142a46`, `192.168.1.1:7070/webcam`).
- The raw camera feed is rotated **270°** automatically so it sits upright on both the round screen and the web dashboard.
- Because this style of RC camera only allows **one video viewer at a time**, the UNO Q acts as the single receiver, then shares the processed stream with your browser, the AI models, and the round screen.

### E. The Wireless Plant & Room Sensor Node (ESP32)
- A separate **ESP32** board connected to:
  - **`DHT11`** (`GPIO 4`) → Reads **air temperature** (°C), **relative humidity** (%), and calculates **heat index**.
  - **`HW-103`** (`GPIO 34`, powered from **3.3V only**) → Reads **soil moisture** as both a raw analog reading and a calibrated percentage (`DRY` / `MOIST` / `WET`).
- It communicates strictly over **Bluetooth Low Energy (BLE)**—with **zero Wi-Fi**. That is intentional: it leaves the RC UFO camera's Wi-Fi network completely free and avoids wireless slot conflicts.
- Even while the ESP32 broadcasts BLE sensor data continuously, the UNO Q stays connected to the `HC-05` robot car over Bluetooth Classic at the same time with sub-millisecond drive latency.

---

## 3. How the AI Systems Work

### 1. 24/7 Object Detection (`YOLOX`)
- Continuously scans the upright camera feed in the background.
- Draws labeled bounding boxes with confidence percentages (e.g., `person`, `chair`, `potted plant`, etc.) onto the live web stream.
- Used both for awareness and for **`YOLO FOLLOW`** / **`AUTO-PILOT`** target tracking.

### 2. Depth & Obstacle Vision (`MiDaS v2.1 small`)
- Because a single regular camera has no laser/LiDAR sensor, the rover uses **MiDaS**—an AI model that turns a flat 2D camera photo into a **distance/depth heatmap**.
- The rover splits the view in front of it into **5 sectors** (`FL` Far Left, `L` Left, `CTR` Center, `R` Right, `FR` Far Right) and estimates how close walls or furniture are in each direction.
- This lets it steer toward the most open corridor and detect **wall traps** (when you're right up against a flat wall) in almost any room.

### 3. Plant Species & Health Classifier (`53-Class ONNX AI`)
- Combines two crop-disease vision models (`30` classes + `23` classes = **53 classes across 11 crops**, including Banana, Cauliflower, Chilli, Groundnut, Radish, Corn, Cotton, Jute, Rice, Sugarcane, and Wheat) plus a fast green-leaf color check.
- You can either **scan from the live rover camera** or **upload any leaf photo** from your computer/phone.
- It gives a clear **`GOOD`** (healthy), **`BAD`** (stressed/diseased), or **`NO_PLANT`** verdict, along with confidence, detected condition, a soil/climate-aware recommendation, and a history log of recent scans.

### 4. Onboard Rover AI Advisor (`Qwen3.5-0.8B` Local LLM)
- Runs locally on the UNO Q (with a fallback to host Ollama if needed, and a live telemetry summary fallback if no LLM is reachable).
- You can type questions or click quick prompts like *System Summary*, *Crop & Soil Advice*, or *Nav Safety Check*.
- It reads the **actual live snapshot** (camera status, Bluetooth car state, navigation mode, MiDaS obstacle levels, latest plant scan, and ESP32 BLE soil/temp readings) and responds in plain English.

---

## 4. How the Round Screen Works (Special Rules)

To keep the handheld `240×240` round screen smooth and uncluttered:
- **In `MANUAL` mode:** It shows the live, smooth camera feed (compressed into compact Bayer-dithered `120×120` updates and scaled up sharply on the display), plus a subtle crosshair, status ring, current drive command, mini joystick dot, and your custom message banner if one is active.
- **In `YOLO`, `AUTOPILOT`, or `ROUTE` mode:** Camera video is **intentionally turned off** on the round screen (saving processing power and wireless bandwidth), and the display switches to a clean **Autonomous Status Card** showing the active mode, current drive command, vision/navigation status, `CAM FEED: MANUAL ONLY`, link badges (`CAM`/`BT`), and any active `D3` or web message.
- **Custom messages:** Pressing the physical **`D3` button** cycles through built-in field messages (and clears back to blank). You can also type or clear any custom message (up to 26 characters) from the web dashboard.

---

## 5. The 4 Driving & Navigation Modes

| Mode | What Happens |
|---|---|
| **`MANUAL`** | You drive directly using the joystick, keyboard (`W`/`A`/`S`/`D` or arrows, `Space` = Stop), or web D-pad. Round screen shows live video. |
| **`YOLO FOLLOW`** | The car turns and drives toward the configured target object (e.g., `person`). |
| **`AUTO-PILOT`** | Full vision navigation: follows targets if seen, avoids close furniture/walls using **MiDaS** 5-sector depth, detects if the car is physically stuck (when the image stops changing while driving forward), backs up, and alternates left/right escapes to break free of corners. You can tune **Avoid Sensitivity**, **Stall Recovery time**, and **Target Absent** behavior (*Roam Open Corridors* vs *Hold & Scan*). |
| **`ROUTE PATROL`** | Runs a timed sequence of moves (`square`, `perimeter`, `plant_scout`, `scan360`, `sweep`, `slalom`, or your own custom route). Supports **Pause/Resume**, live progress bar, **Looping**, **Obstacle Guard** (pauses automatically if MiDaS or YOLO sees a blockage ahead), adding/deleting legs, reordering legs (`▲`/`▼`), tweaking durations (`±0.2s`), and **recording your joystick movements** into a new route. |

---

## 6. The Web Dashboard Screens

The browser dashboard is organized into clean tabs so it stays easy to use:
1. **Robot Cockpit:** Live FPV stream, drive D-pad, quick mode toggle, round screen message box, and quick E-STOP.
2. **Vision AI:** Live camera + YOLOX detections list, RTSP/target/confidence settings, and navigation radar preview.
3. **Navigation:** Full MiDaS depth heatmap, 5-sector clearance bars, Auto-Pilot tuning sliders, patrol presets, pause/resume/record controls, progress bar, and interactive waypoint editor.
4. **Agriculture:** Live plant camera scan, photo upload, crop pack selector, `GOOD`/`BAD` verdict banner, recommendations, and recent scan history.
5. **Sensor Hub:** Live ESP32 BLE temperature, heat index, humidity, soil moisture bar, raw ADC value, and one-click *Set Dry* / *Set Wet* calibration.
6. **System Diagnostics:** `HC-05` Bluetooth scanner/pairing, live hardware joystick visualizer + Zero/Flip/Swap calibration, OLED fit/alignment controls, and Rover AI LLM chat.
7. **All Panels:** Shows everything on one scrolling screen if you prefer a single-page view.

---

## 7. Real-World Data Flow (Step by Step)

```text
[1] RC UFO Camera (Wi-Fi) ──UDP/RTSP──► UNO Q Host Agent (FFmpeg + MiDaS + Plant AI)
                                              │  ▲
[2] ESP32 (DHT11 + Soil)  ──BLE Beacon────────┘  │ Unix Socket + shared files
                                                 ▼
                                    UNO Q Python App Container (:7000)
                                    • YOLOX 24/7 object detection
                                    • Navigation & Route Engine (10 Hz)
                                    • Qwen3.5-0.8B local LLM advisor
                                    • Web Dashboard (Socket.IO + MJPEG)
                                          │              │
                     Manual mode only ────┘              └──► Browser / Phone
                                          ▼
                                 STM32U585 Microcontroller
                                 • Round 240×240 OLED/TFT
                                 • Joystick + D3 Button
```

And for **driving**:
- Joystick / Web D-pad / Auto-Pilot / Route Engine → Python App → Host Agent → **`HC-05` Bluetooth SPP** → Robot Car motors (`F`/`B`/`L`/`R`/`S`).

---

## 8. Key Engineering Details & Limits Worth Knowing

- **Camera connection:** The RC UFO camera accepts only **one** UDP RTSP client cleanly, needs a small UDP wake packet (`0x06 0x01` on port `7099`), and can wedge if abruptly killed. The host agent terminates FFmpeg gracefully so the camera can reset cleanly, with a `6.5s` / `7.0s` stall timeout.
- **STM32 memory headroom:** The round display framebuffer and tile buffers use **87% of the STM32U585's RAM** (`228,488 / 262,144` bytes), so future MCU changes should keep new variables very small.
- **ESP32 flashing:** The BLE-only ESP32 sketch (`esp32_dht11_soil_node/esp32_dht11_soil_node.ino`) needs to be uploaded to your ESP32 board from the Arduino IDE separately from the UNO Q.
- **Safety:** Every dashboard tab has a persistent red **E-STOP** button (`Space` key), the joystick click immediately stops the car, and the Bluetooth link stops the motors automatically if commands stop arriving.
