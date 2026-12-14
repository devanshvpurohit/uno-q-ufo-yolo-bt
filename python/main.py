# SPDX-License-Identifier: MIT
"""
UNO Q UFO YOLO & Bluetooth Car Controller:
  - Receives RC UFO RTSP UDP camera (host FFmpeg primary + OpenCV FFMPEG fallback)
  - Rotates incoming camera stream 90° CW (configurable 0/90/180/270°) before AI & display
  - Runs non-blocking async YOLO (`arduino:object_detection`) while streaming full-FPS FPV
  - Renders smooth 4x4 Ordered-Bayer dithered 6x7x6 RGB565 120x120->240x240 2-band DEFLATE video
  - Drives AFMotor.h Bluetooth SPP car ('F', 'B', 'L', 'R', 'S') via A0/A1/D2 joystick, Web, or YOLO
"""

from __future__ import annotations

import atexit
import base64
from io import BytesIO
import json
import os
from pathlib import Path
import re
import signal
import socket
import struct
import threading
import time
from typing import Any
import zlib

import numpy as np
from PIL import Image, ImageDraw, ImageOps

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None  # type: ignore[assignment]

try:
    from arduino.app_bricks.object_detection import ObjectDetection
    from arduino.app_bricks.web_ui import WebUI
    from arduino.app_utils import App, Bridge, Logger

    logger = Logger("UfoYoloCar")
    HAS_ARDUINO = True
except ImportError:  # Local unit-test stubs outside UNO Q container.
    HAS_ARDUINO = False
    import logging

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    logger = logging.getLogger("UfoYoloCar")

    class ObjectDetection:  # type: ignore[no-redef]
        def __init__(self, confidence: float = 0.45) -> None:
            self.confidence = confidence

        def detect(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
            return {"detection": []}

        def draw_bounding_boxes(self, img: Image.Image, _raw: Any) -> Image.Image:
            return img

    class Bridge:  # type: ignore[no-redef]
        @staticmethod
        def provide(name: str, handler: Any) -> None:
            logger.debug("Stub Bridge.provide(%s)", name)

        @staticmethod
        def notify(name: str, *args: Any) -> None:
            logger.debug("Stub Bridge.notify(%s, %d args)", name, len(args))

        @staticmethod
        def call(name: str, *args: Any, **kwargs: Any) -> Any:
            logger.debug("Stub Bridge.call(%s)", name)
            return "2048,2048,0,2048,2048,0,0,0,0,0,0"

    class WebUI:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._routes: dict[tuple[str, str], Any] = {}
            self._ws: dict[str, Any] = {}
            self._on_connect = None
            self._on_disconnect = None

        def expose_api(self, method: str, path: str, function: Any) -> None:
            self._routes[(method, path)] = function

        def on_connect(self, cb: Any) -> None:
            self._on_connect = cb

        def on_disconnect(self, cb: Any) -> None:
            self._on_disconnect = cb

        def on_message(self, event: str, cb: Any) -> None:
            self._ws[event] = cb

        def send_message(self, event: str, payload: Any, room: str | None = None) -> None:
            pass

    class _StubApp:
        def run(self, user_loop: Any = None) -> None:
            pass

    App = _StubApp()  # type: ignore[assignment]

try:
    from arduino.app_bricks.llm import LargeLanguageModel

    HAS_LLM = True
except ImportError:
    LargeLanguageModel = None  # type: ignore[assignment]
    HAS_LLM = False

ROOT_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT_DIR / "assets"
DATA_DIR = ROOT_DIR / "data"
CONFIG_PATH = DATA_DIR / "config.json"
HOST_CAM_PATH = DATA_DIR / "cam_frame.jpg"
HOST_DEPTH_PATH = DATA_DIR / "depth_map.jpg"
HOST_PLANT_PATH = DATA_DIR / "plant_scan.jpg"
HOST_PLANT_UPLOAD_PATH = DATA_DIR / "plant_upload.jpg"
HOST_STATUS_PATH = DATA_DIR / "host_status.json"
HOST_SOCK_PATH = DATA_DIR / "host_cmd.sock"

TFT_W = 120
TFT_H = 120
CHUNK_BYTES = 200
COMP_BUF_MAX = 8192

MODE_XOR = 0x01
MODE_LOW_HALF = 0x02
MODE_INTERLACE = 0x04
MODE_ODD_FIELD = 0x08

CAR_COMMANDS = ("forward", "backward", "left", "right", "stop")
JOY_ACTIONS = {"zero": 0, "flip_x": 1, "flip_y": 2, "swap_xy": 3}
DRIVE_MODES = ("manual", "yolo", "autopilot", "route")
NAV_OBSTACLE_CLASSES = frozenset({
    "person", "chair", "couch", "potted plant", "bed", "dining table",
    "tv", "refrigerator", "bicycle", "car", "motorcycle", "suitcase",
})
NAV_ROUTE_PRESETS: dict[str, list[dict[str, Any]]] = {
    "square": [
        {"cmd": "forward", "dur": 1.2}, {"cmd": "right", "dur": 0.55},
        {"cmd": "forward", "dur": 1.2}, {"cmd": "right", "dur": 0.55},
        {"cmd": "forward", "dur": 1.2}, {"cmd": "right", "dur": 0.55},
        {"cmd": "forward", "dur": 1.2}, {"cmd": "right", "dur": 0.55},
    ],
    "perimeter": [
        {"cmd": "forward", "dur": 2.0}, {"cmd": "right", "dur": 0.55},
        {"cmd": "forward", "dur": 1.4}, {"cmd": "right", "dur": 0.55},
        {"cmd": "forward", "dur": 2.0}, {"cmd": "right", "dur": 0.55},
        {"cmd": "forward", "dur": 1.4}, {"cmd": "right", "dur": 0.55},
    ],
    "plant_scout": [
        {"cmd": "forward", "dur": 1.1}, {"cmd": "stop", "dur": 1.2},
        {"cmd": "right", "dur": 0.45}, {"cmd": "forward", "dur": 1.1},
        {"cmd": "stop", "dur": 1.2}, {"cmd": "left", "dur": 0.45},
    ],
    "scan360": [
        {"cmd": "left", "dur": 0.45}, {"cmd": "stop", "dur": 0.65},
        {"cmd": "left", "dur": 0.45}, {"cmd": "stop", "dur": 0.65},
        {"cmd": "left", "dur": 0.45}, {"cmd": "stop", "dur": 0.65},
        {"cmd": "left", "dur": 0.45}, {"cmd": "stop", "dur": 0.65},
        {"cmd": "left", "dur": 0.45}, {"cmd": "stop", "dur": 0.65},
        {"cmd": "left", "dur": 0.45}, {"cmd": "stop", "dur": 0.65},
    ],
    "sweep": [
        {"cmd": "forward", "dur": 1.5}, {"cmd": "left", "dur": 0.55},
        {"cmd": "forward", "dur": 0.8}, {"cmd": "left", "dur": 0.55},
        {"cmd": "forward", "dur": 1.5}, {"cmd": "right", "dur": 0.55},
    ],
    "slalom": [
        {"cmd": "forward", "dur": 1.0}, {"cmd": "left", "dur": 0.45},
        {"cmd": "forward", "dur": 1.0}, {"cmd": "right", "dur": 0.45},
    ],
}

D3_TFT_PRESETS: tuple[str, ...] = (
    "",
    "FIELD OK - READY",
    "PLANT SCAN ACTIVE",
    "HOLD SW: AUTO NAV",
    "CHECK SOIL & TEMP",
    "RETURN TO BASE",
)

SUPPORTED_LANGS: dict[str, str] = {
    "en": "English",
    "hi": "Hindi",
    "te": "Telugu",
    "kn": "Kannada",
}

DEFAULT_CONFIG: dict[str, Any] = {
    "lang": "en",
    "rtsp_url": "rtsp://192.168.1.1:7070/webcam",
    "rotation": 270,         # Upright camera angle before YOLO & Web stream
    "tft_align_deg": 0,      # Rotated +45° CW back toward 0° flat alignment (live adjustable)
    "fit_mode": "fit",       # "fit" fills 240x240 circular TFT edge-to-edge; "contain" keeps full frame
    "dither": True,          # Ordered 4x4 Bayer dither for silky smooth camera gradients
    "yolo_enabled": True,    # Continuous 24/7 YOLO detection + TFT box overlays
    "depth_enabled": True,   # Continuous MiDaS v2.1 small depth estimation for all-room nav
    "target_class": "person",
    "confidence": 0.28,
    "bt_target": "HC-05",
    "bt_pin": "1234",
    "esp_url": "",           # Optional direct ESP32 URL e.g. http://192.168.1.105/sensors
    "esp_serial": "auto",    # "auto", "/dev/ttyUSB0", or "off"
    "ble_sensors": True,     # Auto-listens for ESP32 BLE beacon (ENABLE_BLE_BEACON 1) alongside Wi-Fi/USB
    "soil_dry_raw": 0,       # 0 = use ESP32 default; >0 overrides live 12-bit dry ADC calibration
    "soil_wet_raw": 0,       # 0 = use ESP32 default; >0 overrides live 12-bit wet ADC calibration
    "soil_alert_pct": 30,
    "plant_watch": False,    # Optional continuous background plant classification (~3s cadence)
    "plant_pack": "all",     # "all" (53 classes / 11 crops), "frey", or "agrivision"
    "plant_conf": 0.25,
    "low_bw_mode": False,    # 5G RedCap / Low-Bandwidth Telemetry Slice mode
    "nav_avoid_thresh": 0.66, # MiDaS proximity threshold (0.45-0.88) for obstacle turn
    "nav_roam_mode": "roam",  # "roam" = explore open corridors, "hold" = wait on target
    "nav_unstick_sec": 1.35,  # Seconds of stalled forward video before escape maneuver
}


def build_video_palette() -> tuple[bytes, np.ndarray]:
    """
    Build a perceptual 6x7x6 RGB cube (252 colors, extra green granularity) + 4 grayscale stops = 256 colors.
    Returns (pal_rgb565_512bytes, bayer_4x4_tile_120x120_float32).
    """
    r_vals = [0, 51, 102, 153, 204, 255]
    g_vals = [0, 42, 85, 128, 170, 212, 255]
    b_vals = [0, 51, 102, 153, 204, 255]

    rgb_list: list[tuple[int, int, int]] = []
    for r in r_vals:
        for g in g_vals:
            for b in b_vals:
                rgb_list.append((r, g, b))
    for gray in (26, 76, 178, 229):
        rgb_list.append((gray, gray, gray))
    assert len(rgb_list) == 256

    pal565 = bytearray(512)
    for idx, (r, g, b) in enumerate(rgb_list):
        c565 = ((r & 0xF8) << 8) | ((g & 0xFC) << 3) | (b >> 3)
        struct.pack_into("<H", pal565, idx * 2, c565)

    bayer4 = (
        np.array(
            [
                [0, 8, 2, 10],
                [12, 4, 14, 6],
                [3, 11, 1, 9],
                [15, 7, 13, 5],
            ],
            dtype=np.float32,
        )
        - 7.5
    ) / 16.0
    bayer_full = np.tile(bayer4, (TFT_H // 4, TFT_W // 4))
    return bytes(pal565), bayer_full


PAL_BYTES, BAYER_120 = build_video_palette()


def rotate_pil_image(img: Image.Image, deg: int) -> Image.Image:
    """Rotate PIL image cleanly by 0, 90, 180, or 270 degrees clockwise."""
    d = int(deg) % 360
    if d == 90:
        return img.transpose(Image.Transpose.ROTATE_270)
    if d == 180:
        return img.transpose(Image.Transpose.ROTATE_180)
    if d == 270:
        return img.transpose(Image.Transpose.ROTATE_90)
    return img


def quantize_smooth_tft_indices(
    pil_img: Image.Image,
    fit_mode: str = "fit",
    use_dither: bool = True,
    prev_rgb_arr: np.ndarray | None = None,
    align_deg: int = 0,
) -> tuple[bytes, np.ndarray]:
    """
    Resize (and optionally tilt-align) frame cleanly to 120x120, apply temporal noise-gate + EMA,
    boost IPS contrast/color punch, and Ordered 4x4 Bayer dither onto 6x7x6 RGB565 LUT.
    Returns (indices_14400_bytes, stabilized_rgb_120x120x3_int16).
    """
    rgb_img = pil_img.convert("RGB")
    bg_col = (8, 12, 22)
    if align_deg % 360 != 0:
        if fit_mode == "contain":
            canvas = ImageOps.pad(rgb_img, (240, 240), method=Image.Resampling.BILINEAR, color=bg_col)
        else:
            canvas = ImageOps.fit(rgb_img, (240, 240), method=Image.Resampling.BILINEAR)
        rot_sq = canvas.rotate(-align_deg, resample=Image.Resampling.BILINEAR, fillcolor=bg_col)
        resized = rot_sq.resize((TFT_W, TFT_H), Image.Resampling.BILINEAR)
    elif fit_mode == "contain":
        resized = ImageOps.pad(rgb_img, (TFT_W, TFT_H), method=Image.Resampling.BILINEAR, color=bg_col)
    else:
        resized = ImageOps.fit(rgb_img, (TFT_W, TFT_H), method=Image.Resampling.BILINEAR)

    arr_i16 = np.asarray(resized, dtype=np.int16)
    if prev_rgb_arr is not None and prev_rgb_arr.shape == arr_i16.shape:
        # 3-zone temporal filter: freeze RTSP camera grain (<13), blend slow shifts (<22), snap motion (>=22)
        diff_max = np.max(np.abs(arr_i16 - prev_rgb_arr), axis=2)
        static_mask = diff_max < 13
        smooth_mask = (diff_max >= 13) & (diff_max < 22)
        blended = (prev_rgb_arr + arr_i16 * 3) >> 2
        arr_i16 = np.where(
            static_mask[:, :, None],
            prev_rgb_arr,
            np.where(smooth_mask[:, :, None], blended, arr_i16),
        )

    arr = arr_i16.astype(np.float32)
    # Subtle IPS saturation + contrast boost so GC9A01A video looks vivid instead of milky
    luma = (arr[:, :, 0] * 0.299 + arr[:, :, 1] * 0.587 + arr[:, :, 2] * 0.114)[:, :, None]
    arr = luma + (arr - luma) * 1.22
    arr = (arr - 124.0) * 1.15 + 124.0

    r = arr[:, :, 0]
    g = arr[:, :, 1]
    b = arr[:, :, 2]

    if use_dither:
        r = r + BAYER_120 * 32.0
        g = g + BAYER_120 * 26.0
        b = b + BAYER_120 * 32.0

    ri = np.clip(np.rint(r * (5.0 / 255.0)), 0, 5).astype(np.uint8)
    gi = np.clip(np.rint(g * (6.0 / 255.0)), 0, 6).astype(np.uint8)
    bi = np.clip(np.rint(b * (5.0 / 255.0)), 0, 5).astype(np.uint8)
    idx = (ri * np.uint8(42)) + (gi * np.uint8(6)) + bi
    return idx.tobytes(), arr_i16


def compress_raw_deflate(payload: bytes) -> bytes:
    comp = zlib.compressobj(level=3, method=zlib.DEFLATED, wbits=-10, memLevel=7)
    return comp.compress(payload) + comp.flush()


def encode_tft_frame(
    cur_idx: bytes,
    displayed_idx: bytearray,
    force_keyframe: bool = False,
    interlace_field: int = 0,
) -> tuple[bytes, int, str]:
    """
    Encode full 120x120 frame in ONE RouterBridge call using 3-tier DEFLATE:
      - 120x120 XOR / KEY
      - 60x120 TURBO (2x horizontal)
      - 60x60 SCAN (interlaced fallback)
    """
    expected = TFT_W * TFT_H
    if len(cur_idx) != expected:
        return b"", 0, "INVALID"

    if not force_keyframe and len(displayed_idx) == expected:
        if bytes(displayed_idx) == cur_idx:
            return b"", 0, "IDLE"

    if not force_keyframe and len(displayed_idx) == expected:
        xor_raw = np.bitwise_xor(
            np.frombuffer(cur_idx, dtype=np.uint8),
            np.frombuffer(displayed_idx, dtype=np.uint8),
        ).tobytes()
        comp_xor = compress_raw_deflate(xor_raw)
        if len(comp_xor) <= COMP_BUF_MAX:
            displayed_idx[:] = cur_idx
            return comp_xor, MODE_XOR, "120x120 XOR"

    comp_key = compress_raw_deflate(cur_idx)
    if len(comp_key) <= COMP_BUF_MAX:
        displayed_idx[:] = cur_idx
        return comp_key, 0, "120x120 HD"

    lo_bytes = bytes(
        cur_idx[y * TFT_W + x]
        for y in range(TFT_H)
        for x in range(0, TFT_W, 2)
    )
    comp_lo = compress_raw_deflate(lo_bytes)
    if len(comp_lo) <= COMP_BUF_MAX:
        for y in range(TFT_H):
            row_off = y * TFT_W
            for x0 in range(0, TFT_W, 2):
                v = cur_idx[row_off + x0]
                displayed_idx[row_off + x0] = v
                displayed_idx[row_off + x0 + 1] = v
        return comp_lo, MODE_LOW_HALF, "60x120 TURBO"

    field = interlace_field & 1
    scan_bytes = bytes(
        cur_idx[y * TFT_W + x]
        for y in range(field, TFT_H, 2)
        for x in range(0, TFT_W, 2)
    )
    comp_scan = compress_raw_deflate(scan_bytes)
    if len(comp_scan) <= COMP_BUF_MAX:
        for y in range(field, TFT_H, 2):
            row_off = y * TFT_W
            for x0 in range(0, TFT_W, 2):
                v = cur_idx[row_off + x0]
                displayed_idx[row_off + x0] = v
                displayed_idx[row_off + x0 + 1] = v
        flags = MODE_LOW_HALF | MODE_INTERLACE | (MODE_ODD_FIELD if field else 0)
        return comp_scan, flags, "60x60 SCAN"

    return b"", 0, "DROP"


def parse_joy_csv(csv_text: str) -> dict[str, int] | None:
    parts = [p.strip() for p in str(csv_text or "").split(",")]
    if len(parts) < 11:
        return None
    try:
        vals = [int(p) for p in parts[:11]]
    except ValueError:
        return None
    return {
        "raw_x": vals[0],
        "raw_y": vals[1],
        "sw_down": vals[2],
        "center_x": vals[3],
        "center_y": vals[4],
        "flags": vals[5],
        "flush_ms": vals[6],
        "tft_fps_x10": vals[7],
        "frames_rx": vals[8],
        "bad_frames": vals[9],
        "auto_mode": vals[10],
    }


def normalize_stick(
    raw_x: int,
    raw_y: int,
    center_x: int,
    center_y: int,
    flags: int,
    deadzone: float = 0.16,
) -> tuple[float, float]:
    def _axis(val: int, ctr: int) -> float:
        delta = val - ctr
        span = (4095 - ctr) if delta >= 0 else ctr
        norm = delta / max(200.0, float(span))
        if abs(norm) < deadzone:
            return 0.0
        scaled = (abs(norm) - deadzone) / max(0.01, 1.0 - deadzone)
        return max(-1.0, min(1.0, scaled if norm >= 0 else -scaled))

    nx = _axis(raw_x, center_x)
    ny = _axis(raw_y, center_y)
    if flags & 0x04:
        nx, ny = ny, nx
    if flags & 0x01:
        nx = -nx
    if flags & 0x02:
        ny = -ny
    return nx, ny


def joystick_to_car_cmd(nx: float, ny: float, threshold: float = 0.35) -> str:
    if abs(ny) >= abs(nx):
        if ny >= threshold:
            return "forward"
        if ny <= -threshold:
            return "backward"
    else:
        if nx <= -threshold:
            return "left"
        if nx >= threshold:
            return "right"
    return "stop"


def decide_yolo_follow_cmd(
    detections: list[dict[str, Any]],
    img_w: int,
    target_class: str = "person",
) -> tuple[str, dict[str, Any] | None]:
    """Pick highest-confidence matching target and steer Left/Forward/Right."""
    tgt = str(target_class or "").strip().lower()
    best: dict[str, Any] | None = None
    best_conf = -1.0
    for d in detections:
        lbl = str(d.get("label", "")).strip().lower()
        if tgt not in ("", "*", "any") and lbl != tgt:
            continue
        conf = float(d.get("confidence", 0.0))
        if conf > best_conf:
            best_conf = conf
            best = d

    if best is None or img_w <= 0:
        return "stop", None

    bbox = best.get("bbox", [0, 0, 0, 0])
    cx = (float(bbox[0]) + float(bbox[2])) * 0.5
    rel_x = cx / float(img_w)
    if rel_x < 0.36:
        return "left", best
    if rel_x > 0.64:
        return "right", best
    return "forward", best


def _bbox_metrics(det: dict[str, Any], img_w: int, img_h: int) -> tuple[float, float]:
    """Return (center_x_frac, area_frac) for a normalized detection dict."""
    bbox = det.get("bbox", [0, 0, 0, 0])
    if len(bbox) < 4 or img_w <= 0 or img_h <= 0:
        return 0.5, 0.0
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    w = max(0.0, x2 - x1)
    h = max(0.0, y2 - y1)
    cx = (x1 + x2) * 0.5 / float(img_w)
    area = (w * h) / float(img_w * img_h)
    return cx, area


class NavMemory:
    """Lightweight 25x25 dead-reckoned occupancy, visited-cell, and goal memory."""

    def __init__(self, size: int = 25) -> None:
        self.size = size
        self.reset()

    def reset(self) -> None:
        c = float(self.size // 2)
        self.x = c
        self.y = c
        self.heading_deg = 0.0  # 0=North (+y), 90=East (+x)
        self.visited: dict[tuple[int, int], int] = {(int(c), int(c)): 1}
        self.blocked: dict[tuple[int, int], float] = {}
        self.health_cells: dict[tuple[int, int], dict[str, Any]] = {}
        self.goal: tuple[float, float] | None = None
        self.goal_reached = False
        self.progress_ok = True
        self.last_costs: list[float] = [0.2, 0.2, 0.2, 0.2, 0.2]

    def _clamp_cell(self, gx: float, gy: float) -> tuple[int, int]:
        return (
            max(0, min(self.size - 1, int(round(gx)))),
            max(0, min(self.size - 1, int(round(gy)))),
        )

    def set_goal(self, gx: float, gy: float) -> None:
        self.goal = (
            max(0.0, min(float(self.size - 1), float(gx))),
            max(0.0, min(float(self.size - 1), float(gy))),
        )
        self.goal_reached = False

    def clear_goal(self) -> None:
        self.goal = None
        self.goal_reached = False

    def project_ahead(self, rel_deg: float = 0.0, dist_cells: float = 1.4) -> tuple[int, int]:
        import math
        rad = math.radians(self.heading_deg + rel_deg)
        return self._clamp_cell(self.x + math.sin(rad) * dist_cells, self.y + math.cos(rad) * dist_cells)

    def mark_ahead_blocked(self, rel_deg: float = 0.0, dist_cells: float = 1.4) -> None:
        cell = self.project_ahead(rel_deg=rel_deg, dist_cells=dist_cells)
        self.blocked[cell] = time.time()
        if len(self.blocked) > 120:
            oldest = min(self.blocked, key=lambda k: self.blocked[k])
            self.blocked.pop(oldest, None)

    def stamp_health(self, status: str, soil_pct: Any = None, vpd_kpa: Any = None, severity_pct: Any = None) -> None:
        st = str(status or "").upper()
        if st not in ("HEALTHY", "WATER_STRESS", "DISEASE_RISK", "HEAT_WARNING"):
            return
        cell = self._clamp_cell(self.x, self.y)
        self.health_cells[cell] = {
            "x": cell[0],
            "y": cell[1],
            "status": st,
            "soil_pct": soil_pct,
            "vpd_kpa": vpd_kpa,
            "severity_pct": severity_pct,
            "ts": round(time.time(), 1),
        }
        if len(self.health_cells) > 160:
            oldest = min(self.health_cells, key=lambda k: self.health_cells[k]["ts"])
            self.health_cells.pop(oldest, None)

    def update_motion(self, cmd: str, dt: float, motion_score: float, cam_connected: bool = True) -> None:
        import math
        dt = max(0.0, min(0.5, float(dt)))
        if cmd == "left":
            self.heading_deg = (self.heading_deg - 95.0 * dt) % 360.0
            self.progress_ok = True
            return
        if cmd == "right":
            self.heading_deg = (self.heading_deg + 95.0 * dt) % 360.0
            self.progress_ok = True
            return
        if cmd in ("forward", "backward"):
            moving = (not cam_connected) or (motion_score >= 1.15)
            self.progress_ok = moving
            if moving:
                step = (1.15 * dt) * (1.0 if cmd == "forward" else -0.85)
                rad = math.radians(self.heading_deg)
                self.x = max(0.0, min(float(self.size - 1), self.x + math.sin(rad) * step))
                self.y = max(0.0, min(float(self.size - 1), self.y + math.cos(rad) * step))
                cell = self._clamp_cell(self.x, self.y)
                self.visited[cell] = self.visited.get(cell, 0) + 1
                self.blocked.pop(cell, None)
                if self.goal is not None:
                    dist = math.hypot(self.goal[0] - self.x, self.goal[1] - self.y)
                    if dist <= 0.85:
                        self.goal_reached = True
        else:
            self.progress_ok = True

    def score_sectors(self, sector_prox: list[float], avoid_t: float) -> tuple[list[float], str, float]:
        import math
        secs = [float(sector_prox[i]) if i < len(sector_prox) else 0.3 for i in range(5)]
        angles = (-44.0, -22.0, 0.0, 22.0, 44.0)
        costs: list[float] = []
        now_t = time.time()

        goal_ang: float | None = None
        if self.goal is not None and not self.goal_reached:
            dx, dy = self.goal[0] - self.x, self.goal[1] - self.y
            goal_ang = math.degrees(math.atan2(dx, dy))

        for i, ang in enumerate(angles):
            cost = secs[i]
            cell = self.project_ahead(rel_deg=ang, dist_cells=1.35)
            if cell in self.blocked and (now_t - self.blocked[cell]) < 45.0:
                cost += 0.30
            v_cnt = self.visited.get(cell, 0)
            if v_cnt == 0:
                cost -= 0.14  # exploration novelty bonus
            else:
                cost += 0.06 * min(4, v_cnt)
            if goal_ang is not None:
                diff = math.radians((self.heading_deg + ang) - goal_ang)
                cost -= 0.22 * math.cos(diff)
            costs.append(round(cost, 3))

        self.last_costs = costs
        best_idx = min(range(5), key=lambda i: costs[i])
        best_dir = "left" if best_idx <= 1 else ("right" if best_idx >= 3 else "forward")
        near_c = secs[2]
        if near_c >= max(0.45, avoid_t - 0.10):
            speed_scale = 0.48
        elif best_dir != "forward" or near_c >= 0.42:
            speed_scale = 0.75
        else:
            speed_scale = 1.0
        return costs, best_dir, speed_scale

    def snapshot(self) -> dict[str, Any]:
        import math
        goal_dist = None
        if self.goal is not None:
            goal_dist = round(math.hypot(self.goal[0] - self.x, self.goal[1] - self.y), 2)
        counts = {"HEALTHY": 0, "WATER_STRESS": 0, "DISEASE_RISK": 0, "HEAT_WARNING": 0}
        for info in self.health_cells.values():
            st = str(info.get("status", ""))
            if st in counts:
                counts[st] += 1
        baseline = max(len(self.health_cells), len(self.visited), 1)
        water_saved_pct = round(max(0.0, (1.0 - (counts["WATER_STRESS"] / float(baseline))) * 100.0), 1) if self.health_cells else None
        return {
            "grid_size": self.size,
            "pose": {"x": round(self.x, 2), "y": round(self.y, 2), "heading_deg": round(self.heading_deg, 1)},
            "visited_count": len(self.visited),
            "blocked_count": len(self.blocked),
            "visited": [[k[0], k[1]] for k in list(self.visited.keys())[-80:]],
            "blocked": [[k[0], k[1]] for k in list(self.blocked.keys())[-60:]],
            "health_cells": list(self.health_cells.values())[-120:],
            "farm_counts": counts,
            "water_saved_pct": water_saved_pct,
            "goal": (
                {"x": self.goal[0], "y": self.goal[1], "active": True, "dist": goal_dist, "reached": self.goal_reached}
                if self.goal is not None
                else {"active": False, "reached": False}
            ),
            "sector_costs": list(self.last_costs),
            "progress_ok": self.progress_ok,
        }


def decide_yolo_follow_safe(
    detections: list[dict[str, Any]],
    img_w: int,
    img_h: int,
    target_class: str = "person",
    depth_info: dict[str, Any] | None = None,
    avoid_thresh: float = 0.66,
) -> tuple[str, str, dict[str, Any] | None]:
    """Follow target smoothly while avoiding obstacles between rover and target and holding safe distance."""
    base_cmd, tgt = decide_yolo_follow_cmd(detections, img_w, target_class)
    d_ready = bool(depth_info and depth_info.get("ready"))
    near_c = float(depth_info.get("near_center", 0.0)) if d_ready else 0.0
    near_l = float(depth_info.get("near_left", 0.0)) if d_ready else 0.0
    near_r = float(depth_info.get("near_right", 0.0)) if d_ready else 0.0

    # Safe stop if target already fills frame or is very close
    if tgt is not None:
        cx, area = _bbox_metrics(tgt, img_w, img_h)
        if area >= 0.44 or (d_ready and near_c >= 0.78 and 0.25 <= cx <= 0.75):
            return "stop", "YOLO HOLD DIST", tgt

    # Avoid non-target obstacles between rover and target
    for d in detections:
        if d is tgt:
            continue
        cx, area = _bbox_metrics(d, img_w, img_h)
        lbl = str(d.get("label", "")).strip().lower()
        if lbl in NAV_OBSTACLE_CLASSES and area >= 0.30 and 0.24 <= cx <= 0.76:
            turn = "right" if cx <= 0.50 else "left"
            return turn, f"YOLO OBS {turn[0].upper()}", tgt

    if d_ready and near_c >= max(0.45, float(avoid_thresh)):
        turn = "left" if near_l <= near_r else "right"
        return turn, f"YOLO DEPTH {turn[0].upper()}", tgt

    if tgt is None:
        return "stop", "YOLO SEARCH", None
    return base_cmd, f"YOLO {base_cmd.upper()}", tgt


def decide_autopilot_step(
    detections: list[dict[str, Any]],
    img_w: int,
    img_h: int,
    target_class: str = "person",
    search_elapsed: float = 0.0,
    target_seen_age: float = 99.0,
    unstick_rem: float = 0.0,
    depth_info: dict[str, Any] | None = None,
    escape_dir: str | None = None,
    escape_rem: float = 0.0,
    avoid_thresh: float = 0.66,
    roam_mode: str = "roam",
    nav_memory: NavMemory | None = None,
) -> tuple[str, str, dict[str, Any] | None]:
    """
    All-room Vision + MiDaS Depth + Navigation Memory brain:
      1. Active unstick recovery (backup then turn toward open/unvisited side)
      2. Committed MiDaS escape arc when blocked / close wall trap
      3. Destination arrival hold (when goal reached)
      4. MiDaS wall/furniture proximity avoidance & YOLO obstacle guard
      5. Target arrival hold or proportional steering (with MiDaS safety check)
      6. Memory-guided local path planning & exploration (preferring unvisited clear corridors / goal)
    """
    avoid_t = max(0.45, min(0.88, float(avoid_thresh)))
    if unstick_rem > 0.0:
        if unstick_rem > 0.55:
            return "backward", "UNSTICK BACK", None
        return (escape_dir if escape_dir in ("left", "right") else "right"), "UNSTICK TURN", None

    if nav_memory is not None and nav_memory.goal is not None and nav_memory.goal_reached:
        return "stop", "GOAL REACHED", None

    _, tgt = decide_yolo_follow_cmd(detections, img_w, target_class)

    d_ready = bool(depth_info and depth_info.get("ready"))
    near_c = float(depth_info.get("near_center", 0.0)) if d_ready else 0.0
    near_l = float(depth_info.get("near_left", 0.0)) if d_ready else 0.0
    near_r = float(depth_info.get("near_right", 0.0)) if d_ready else 0.0
    wall_trap = bool(depth_info.get("wall_trap", False)) if d_ready else False
    best_dir = str(depth_info.get("best_dir", "forward")) if d_ready else "forward"
    sectors = list(depth_info.get("sectors", [0.3] * 5)) if d_ready else [0.3] * 5

    # Maintain committed turn escape until minimum timer finishes OR center corridor opens clearly
    clear_thresh = max(0.38, avoid_t - 0.12)
    if escape_rem > 0.0 and escape_dir in ("left", "right"):
        if d_ready and (wall_trap or near_c >= 0.84) and escape_rem > 0.60:
            return "backward", "MIDAS BACK", tgt
        if not d_ready or near_c >= clear_thresh or escape_rem > 0.35:
            return escape_dir, f"MIDAS ESC {escape_dir[0].upper()}", tgt

    if d_ready and (wall_trap or best_dir == "blocked"):
        turn = escape_dir if escape_dir in ("left", "right") else ("left" if near_l <= near_r else "right")
        if wall_trap or near_c >= 0.84:
            return "backward", "MIDAS WALL B", tgt
        return turn, f"MIDAS ESC {turn[0].upper()}", tgt

    for d in detections:
        cx, area = _bbox_metrics(d, img_w, img_h)
        if d is tgt and (area >= 0.48 or (d_ready and near_c >= 0.80)):
            return "stop", "TARGET HOLD", tgt
        lbl = str(d.get("label", "")).strip().lower()
        if d is not tgt and lbl in NAV_OBSTACLE_CLASSES and area >= 0.34 and 0.24 <= cx <= 0.76:
            return ("right" if cx <= 0.50 else "left"), "AVOID OBS", tgt

    if d_ready and near_c >= avoid_t:
        turn = "left" if near_l <= near_r else "right"
        return turn, f"MIDAS AVD {turn[0].upper()}", tgt

    if tgt is not None:
        cx, _area = _bbox_metrics(tgt, img_w, img_h)
        if cx < 0.36:
            return "left", "LOCK LEFT", tgt
        if cx > 0.64:
            return "right", "LOCK RIGHT", tgt
        return "forward", "LOCK FWD", tgt

    if target_seen_age < 0.45:
        return "stop", "HOLD WAIT", None

    if str(roam_mode).strip().lower() == "hold":
        return "stop", "TARGET WAIT", None

    # Local path planner fusing MiDaS free space + visited/blocked/goal memory
    if d_ready:
        phase_t = float(search_elapsed) % 4.6
        if phase_t >= 4.15:
            return "stop", "SCAN YOLO", None
        if nav_memory is not None:
            _costs, plan_dir, _spd = nav_memory.score_sectors(sectors, avoid_t)
            if plan_dir in ("left", "right"):
                return plan_dir, f"PLAN {plan_dir[0].upper()}", None
            return "forward", "PLAN FWD", None
        if best_dir in ("left", "right") and abs(near_l - near_r) >= 0.08:
            return best_dir, f"MIDAS NAV {best_dir[0].upper()}", None
        return "forward", "MIDAS FWD", None

    phase_t = float(search_elapsed) % 4.2
    if phase_t < 1.10:
        return "forward", "SCAN FWD", None
    if phase_t < 1.55:
        return "left", "SCAN LEFT", None
    if phase_t < 2.15:
        return "stop", "SCAN YOLO", None
    if phase_t < 3.25:
        return "forward", "SCAN FWD", None
    if phase_t < 3.70:
        return "right", "SCAN RIGHT", None
    return "stop", "SCAN YOLO", None


def sanitize_route_steps(steps: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    clean: list[dict[str, Any]] = []
    for st in (steps or [])[:60]:
        if not isinstance(st, dict):
            continue
        cmd = str(st.get("cmd", "stop")).strip().lower()
        if cmd not in CAR_COMMANDS:
            continue
        try:
            dur = round(max(0.15, min(15.0, float(st.get("dur", 0.8)))), 2)
        except (TypeError, ValueError):
            dur = 0.8
        clean.append({"cmd": cmd, "dur": dur})
    return clean


def draw_yolo_boxes(
    img: Image.Image,
    detections: list[dict[str, Any]],
    target_box: dict[str, Any] | None = None,
) -> Image.Image:
    """Stamp bold high-contrast bounding boxes + corner brackets legible on both TFT and Web."""
    if not detections:
        return img
    out = img.copy()
    draw = ImageDraw.Draw(out)
    for d in detections[:8]:
        bbox = d.get("bbox")
        if not bbox or len(bbox) < 4:
            continue
        x1, y1, x2, y2 = [int(v) for v in bbox[:4]]
        is_target = (target_box is not None) and (d is target_box)
        col = (34, 255, 110) if is_target else (0, 225, 255)
        draw.rectangle((x1, y1, x2, y2), outline=col, width=3 if is_target else 2)
        blen = max(6, min(14, (x2 - x1) // 4, (y2 - y1) // 4))
        for cx, cy, sx, sy in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
            draw.line((cx, cy, cx + sx * blen, cy), fill=(255, 255, 255), width=2)
            draw.line((cx, cy, cx, cy + sy * blen), fill=(255, 255, 255), width=2)
        raw_c = float(d.get("confidence", 0.0))
        pct = int(round(raw_c if raw_c > 1.0 else raw_c * 100.0))
        label = f"{d.get('label', 'obj')} {pct}%"
        ty = max(2, y1 - 14)
        draw.rectangle((x1, ty, x1 + len(label) * 6 + 8, ty + 13), fill=(8, 14, 26), outline=col, width=1)
        draw.text((x1 + 4, ty + 2), label, fill=col)
    return out


def make_placeholder_jpeg(title: str, subtitle: str) -> bytes:
    img = Image.new("RGB", (320, 320), (10, 18, 32))
    draw = ImageDraw.Draw(img)
    draw.rectangle((10, 10, 309, 309), outline=(56, 189, 248), width=2)
    draw.text((34, 128), title, fill=(56, 189, 248))
    draw.text((34, 156), subtitle[:38], fill=(203, 213, 225))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=82)
    return buf.getvalue()


class UfoYoloCarService:
    """Async RTSP + 90°-rotated YOLO + smooth 2-band DEFLATE TFT + Bluetooth Car controller."""

    def __init__(self, web_ui: WebUI | None = None, start_threads: bool = True) -> None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        self._ui = web_ui
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self.config = self._load_config()

        self.auto_mode = False
        self.drive_mode = "manual"
        self.nav_phase = "IDLE"
        self.route_steps: list[dict[str, Any]] = list(NAV_ROUTE_PRESETS["square"])
        self.route_preset = "square"
        self.route_idx = 0
        self.route_loop = True
        self.route_avoid = True
        self.route_recording = False
        self.route_paused = False
        self._route_leg_start_ts = 0.0
        self._route_obs_paused = False
        self._route_leg_elapsed_saved = 0.0
        self._nav_search_t0 = time.monotonic()
        self._nav_fwd_since = 0.0
        self._nav_unstick_until = 0.0
        self._nav_escape_dir = "right"
        self._nav_escape_until = 0.0
        self._nav_stuck_count = 0
        self._nav_motion_score = 10.0
        self.nav_memory = NavMemory(size=25)
        self.nav_speed_pct = 100
        self._nav_last_tick_ts = time.monotonic()
        self._prev_nav_gray: np.ndarray | None = None
        self._rec_last_cmd = "stop"
        self._rec_last_ts = 0.0
        self._manual_override_cmd: str | None = None
        self._manual_override_until = 0.0
        self._last_target_seen_ts = -10.0
        self.depth_state: dict[str, Any] = {
            "ready": False,
            "enabled": bool(self.config.get("depth_enabled", True)),
            "model": "MiDaS v2.1 small",
            "ms": None,
            "runs": 0,
            "ts": 0.0,
            "sectors": [0.0, 0.0, 0.0, 0.0, 0.0],
            "near_left": 0.0,
            "near_center": 0.0,
            "near_right": 0.0,
            "wall_trap": False,
            "best_dir": "forward",
            "error": "",
        }
        self.sensors_state: dict[str, Any] = {
            "online": False,
            "node": "esp32-env-1",
            "source": "none",
            "temp_c": None,
            "hum": None,
            "heat_index_c": None,
            "dht_ok": False,
            "soil_raw": 0,
            "soil_pct": 0,
            "soil_dry": False,
            "soil_state": "WAIT",
            "soil_do": -1,
            "rssi": 0,
            "ip": "",
            "seq": 0,
            "uptime_s": 0,
            "age_sec": None,
            "packets": 0,
            "ts": 0.0,
            "esp_url": str(self.config.get("esp_url", "")),
            "esp_serial": str(self.config.get("esp_serial", "auto")),
            "ble_sensors": bool(self.config.get("ble_sensors", True)),
            "soil_dry_raw": int(self.config.get("soil_dry_raw", 0) or 0),
            "soil_wet_raw": int(self.config.get("soil_wet_raw", 0) or 0),
            "soil_alert_pct": int(self.config.get("soil_alert_pct", 30) or 30),
            "error": "",
        }
        self._sensors_direct_ts = 0.0
        self._last_esp_btn_msg = 0
        self._plant_hud_until = 0.0
        self.tft_message = ""
        self.tft_d3_count = 0
        self.llm: Any = None
        self._llm_lock = threading.Lock()
        self._llm_cache: dict[tuple[Any, ...], tuple[float, dict[str, Any]]] = {}
        self._last_scout_step_key: tuple[int, float] = (-1, 0.0)
        self._llm_cache: dict[tuple[Any, ...], tuple[float, dict[str, Any]]] = {}
        self.llm_state: dict[str, Any] = {
            "status": "STANDBY",
            "llm_available": bool(HAS_LLM),
            "llm_used": False,
            "llm_model": "Qwen3.5-0.8B-Q4_0" if HAS_LLM else "host-ollama / telemetry",
            "prompt": "",
            "reply": "",
            "latency_ms": None,
            "updated_at": "",
            "error": "",
        }
        self.plant_state: dict[str, Any] = {
            "ready": False,
            "watch": bool(self.config.get("plant_watch", False)),
            "pack": str(self.config.get("plant_pack", "all")),
            "conf": float(self.config.get("plant_conf", 0.25) or 0.25),
            "num_classes": 53,
            "has_plant": False,
            "plant": "Standby",
            "condition": "Ready to classify leaf / crop",
            "display_name": "Plant Classifier (53 classes + Foliage)",
            "verdict": "WAIT",
            "confidence": 0,
            "recommendation": "Point camera at a plant or upload a leaf image, then click Classify Plant.",
            "detections": [],
            "scan_ms": None,
            "scans": 0,
            "error": "",
            "history": [],
        }

        self.detector: ObjectDetection | None = None
        self.detections: list[dict[str, Any]] = []
        self.target_det: dict[str, Any] | None = None
        self.yolo_ms: float | None = None
        self.yolo_runs: int = 0

        self.cam_status = "CONNECTING"
        self.cam_source = "host_ffmpeg"
        self.cam_error = ""
        self.cam_fps = 0.0
        self.cam_size = [0, 0]
        self.frames_received = 0

        self.bt_state: dict[str, Any] = {
            "status": "DISCONNECTED",
            "target": self.config.get("bt_target", ""),
            "last_command": "stop",
            "last_byte": "S",
            "latency_ms": None,
            "tx_count": 0,
            "error": "",
            "devices": [],
        }

        self.joystick = {
            "raw_x": 2048, "raw_y": 2048, "sw_down": 0,
            "center_x": 2048, "center_y": 2048, "flags": 0,
            "norm_x": 0.0, "norm_y": 0.0,
        }
        self.mcu_connected = False
        self.tft_fps = 0.0
        self.tft_flush_ms = 0
        self.tft_frames_sent = 0
        self.tft_frames_mcu = 0
        self.tft_bad_frames = 0
        self.wire_bytes_last = 0
        self.detail_mode = "IDLE"
        self.host_connected = False
        self.last_bridge_error = ""

        self._raw_yolo_slot: tuple[Image.Image, int, int] | None = None
        self._yolo_cond = threading.Condition()

        self._stream_cond = threading.Condition()
        self._stream_seq = 0
        self._stream_clients = 0
        self._latest_web_jpeg = make_placeholder_jpeg("RC UFO RTSP 270°", self.config["rtsp_url"])
        self._last_cam_stat_sig: tuple[int, int, int] | None = None
        self._last_status_read_ts = 0.0

        self._tft_cond = threading.Condition()
        self._tft_seq = 0
        self._latest_tft_pil: Image.Image = Image.new("RGB", (TFT_W, TFT_H), (10, 18, 32))

        self._last_sent_car_cmd = ""
        self._last_car_send_ts = 0.0
        self._last_hud_sig = ""
        self._ws_clients: set[str] = set()
        self._last_ws_emit = 0.0

        self._threads: list[threading.Thread] = []
        if start_threads:
            self._threads = [
                threading.Thread(target=self._camera_loop, name="ufo-cam", daemon=True),
                threading.Thread(target=self._yolo_loop, name="ufo-yolo", daemon=True),
                threading.Thread(target=self._nav_loop, name="ufo-nav", daemon=True),
                threading.Thread(target=self._tft_loop, name="ufo-tft", daemon=True),
                threading.Thread(target=self._web_state_loop, name="ufo-ws", daemon=True),
            ]
            for t in self._threads:
                t.start()

    def _load_config(self) -> dict[str, Any]:
        cfg = dict(DEFAULT_CONFIG)
        try:
            if CONFIG_PATH.exists():
                loaded = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    cfg.update(loaded)
        except Exception:
            pass
        return cfg

    def _save_config(self) -> None:
        try:
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            CONFIG_PATH.write_text(json.dumps(self.config, indent=2), encoding="utf-8")
        except Exception:
            pass

    def stop(self) -> None:
        self._stop_event.set()
        self._send_car_command("stop", force=True)
        with self._yolo_cond:
            self._yolo_cond.notify_all()
        with self._stream_cond:
            self._stream_cond.notify_all()
        with self._tft_cond:
            self._tft_cond.notify_all()

    def _host_rpc(self, payload: dict[str, Any], timeout: float = 1.5) -> dict[str, Any] | None:
        if not HOST_SOCK_PATH.exists():
            return None
        try:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(timeout)
            sock.connect(str(HOST_SOCK_PATH))
            sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))
            raw = sock.recv(16384)
            sock.close()
            return json.loads(raw.decode("utf-8", "ignore"))
        except Exception:
            return None

    def _send_car_command(self, cmd: str, force: bool = False) -> dict[str, Any]:
        norm = str(cmd or "stop").strip().lower()
        if norm not in CAR_COMMANDS:
            norm = "stop"
        now = time.monotonic()
        with self._lock:
            if not force:
                if norm == self._last_sent_car_cmd and (now - self._last_car_send_ts) < 0.22:
                    return {"ok": True, "command": norm, "skipped": True}
            if self.route_recording and self.drive_mode == "manual" and norm != self._rec_last_cmd:
                dur = round(now - self._rec_last_ts, 2)
                if self._rec_last_ts > 0.0 and dur >= 0.12 and (self._rec_last_cmd != "stop" or dur >= 0.25):
                    if len(self.route_steps) < 60:
                        self.route_steps.append({"cmd": self._rec_last_cmd, "dur": min(15.0, dur)})
                        self.route_preset = "custom"
                self._rec_last_cmd = norm
                self._rec_last_ts = now
            self._last_sent_car_cmd = norm
            self._last_car_send_ts = now
            self.bt_state["last_command"] = norm
            if norm != "forward":
                self._nav_fwd_since = 0.0
            elif self._nav_fwd_since == 0.0:
                self._nav_fwd_since = now

        resp = self._host_rpc({"op": "car_cmd", "cmd": norm}, timeout=0.6)
        if resp and isinstance(resp.get("bt"), dict):
            with self._lock:
                self.bt_state.update(resp["bt"])
                self.host_connected = True
            return {"ok": bool(resp.get("ok")), "command": norm, "bt": dict(self.bt_state)}
        return {"ok": False, "command": norm, "error": "Host BT agent offline"}

    def _poll_host_cam_frame(self, last_host_seq: int, read_frame: bool = True) -> tuple[int, bytes] | None:
        now = time.monotonic()
        try:
            if (not read_frame or (now - self._last_status_read_ts) >= 0.14) and HOST_STATUS_PATH.exists():
                self._last_status_read_ts = now
                st = json.loads(HOST_STATUS_PATH.read_text(encoding="utf-8"))
                age = time.time() - float(st.get("ts", 0.0))
                if age > 3.0:
                    with self._lock:
                        self.host_connected = False
                    return None
                esp_btn_trigger = False
                with self._lock:
                    self.host_connected = True
                    if isinstance(st.get("bt"), dict):
                        self.bt_state.update(st["bt"])
                    if isinstance(st.get("depth"), dict):
                        self.depth_state.update(st["depth"])
                    if isinstance(st.get("plant"), dict):
                        pl_st = st["plant"]
                        self.plant_state.update(pl_st)
                        if pl_st.get("has_plant") and pl_st.get("causal_code"):
                            sens_st = st.get("sensors") if isinstance(st.get("sensors"), dict) else self.sensors_state
                            self.nav_memory.stamp_health(
                                pl_st.get("causal_code", ""),
                                soil_pct=sens_st.get("soil_pct"),
                                vpd_kpa=pl_st.get("vpd_kpa") or sens_st.get("vpd_kpa"),
                                severity_pct=pl_st.get("severity_pct"),
                            )
                    if isinstance(st.get("sensors"), dict):
                        hs = st["sensors"]
                        if float(hs.get("ts", 0.0) or 0.0) >= self._sensors_direct_ts or not self.sensors_state.get("online"):
                            self.sensors_state.update(hs)
                        bf = int(hs.get("btn_msg", hs.get("btn_frey", 0)) or 0)
                        if bf > self._last_esp_btn_msg:
                            self._last_esp_btn_msg = bf
                            esp_btn_trigger = True
                        elif bf < self._last_esp_btn_msg:
                            self._last_esp_btn_msg = bf
                    cam_st = st.get("camera", {})
                    if isinstance(cam_st, dict):
                        self.cam_status = str(cam_st.get("status", self.cam_status))
                        self.cam_error = str(cam_st.get("error", ""))
                        if cam_st.get("cam_fps") is not None:
                            self.cam_fps = float(cam_st.get("cam_fps", 0.0))
                if esp_btn_trigger:
                    self.set_tft_message({"message": f"ESP32 MSG #{self._last_esp_btn_msg}"})

            if read_frame and HOST_CAM_PATH.exists():
                fstat = HOST_CAM_PATH.stat()
                sig = (int(fstat.st_mtime_ns), int(fstat.st_ino), int(fstat.st_size))
                if sig != self._last_cam_stat_sig and fstat.st_size > 64:
                    jpg = HOST_CAM_PATH.read_bytes()
                    if jpg.startswith(b"\xff\xd8"):
                        self._last_cam_stat_sig = sig
                        with self._lock:
                            self.host_connected = True
                        return last_host_seq + 1, jpg
        except Exception:
            pass
        return None

    def _process_raw_jpeg(self, raw_jpg: bytes) -> None:
        pil_raw = Image.open(BytesIO(raw_jpg)).convert("RGB")
        with self._lock:
            rot_deg = int(self.config.get("rotation", 270))
            yolo_on = bool(self.config.get("yolo_enabled", True))
            dets = list(self.detections) if yolo_on else []
            tgt = self.target_det if yolo_on else None
            is_auto = self.auto_mode
            stream_watch = self._stream_clients > 0
            f_cnt = self.frames_received

        pil_rot = pil_raw if (rot_deg % 360) == 0 else rotate_pil_image(pil_raw, rot_deg)
        rw, rh = pil_rot.size

        # Pass rotated PIL image to non-blocking YOLO slot (JPEG encoding deferred to YOLO thread)
        if yolo_on:
            with self._yolo_cond:
                self._raw_yolo_slot = (pil_rot, rw, rh)
                self._yolo_cond.notify()

        # Stamp cached YOLO detections cleanly without blocking FPV frame cadence
        annotated = draw_yolo_boxes(pil_rot, dets, tgt) if yolo_on and dets else pil_rot

        with self._tft_cond:
            self._latest_tft_pil = annotated
            self._tft_seq += 1
            self._tft_cond.notify_all()

        small_gray = np.asarray(pil_rot.convert("L").resize((60, 60), Image.Resampling.BILINEAR), dtype=np.int16)
        if self._prev_nav_gray is not None:
            m_delta = float(np.mean(np.abs(small_gray - self._prev_nav_gray)))
            self._nav_motion_score = self._nav_motion_score * 0.65 + m_delta * 0.35
        self._prev_nav_gray = small_gray

        if stream_watch or (f_cnt % 12) == 0:
            web_buf = BytesIO()
            annotated.save(web_buf, format="JPEG", quality=80)
            web_jpg = web_buf.getvalue()
            with self._stream_cond:
                self._latest_web_jpeg = web_jpg
                self._stream_seq += 1
                self._stream_cond.notify_all()

        with self._lock:
            self.cam_size = [rw, rh]
            self.frames_received += 1
            self.cam_source = "host_ffmpeg" if self.host_connected else "cv2_rtsp"
            if not is_auto and time.monotonic() > self._manual_override_until:
                joy_cmd = joystick_to_car_cmd(float(self.joystick["norm_x"]), float(self.joystick["norm_y"]))
                self._last_hud_cmd = joy_cmd  # noqa: attribute below unused outside lock

    def _camera_loop(self) -> None:
        last_host_seq = 0
        cv_cap = None
        cv_url = ""
        cv_fps_t0 = time.monotonic()
        cv_fps_cnt = 0

        while not self._stop_event.is_set():
            # 1. Prefer host FFmpeg RTSP receiver when active
            host_res = self._poll_host_cam_frame(last_host_seq)
            if host_res is not None:
                last_host_seq, jpg = host_res
                if cv_cap is not None:
                    cv_cap.release()
                    cv_cap = None
                try:
                    self._process_raw_jpeg(jpg)
                except Exception:
                    pass
                self._stop_event.wait(0.002)
                continue

            if self.host_connected:
                # Host agent is up and managing FFmpeg reconnects cleanly
                self._stop_event.wait(0.005)
                continue

            # 2. Direct OpenCV FFMPEG RTSP fallback if host_agent isn't running
            if cv2 is None:
                self._stop_event.wait(0.25)
                continue

            with self._lock:
                url = str(self.config.get("rtsp_url", ""))
            if not url:
                self._stop_event.wait(0.25)
                continue

            if cv_cap is None or cv_url != url:
                if cv_cap is not None:
                    cv_cap.release()
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                    "rtsp_transport;udp|fflags;nobuffer|flags;low_delay|analyzeduration;0|probesize;32768"
                )
                cv_cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
                cv_url = url
                if not cv_cap.isOpened():
                    with self._lock:
                        self.cam_status = "DISCONNECTED"
                        self.cam_error = f"Cannot open {url}"
                    cv_cap.release()
                    cv_cap = None
                    self._stop_event.wait(1.2)
                    continue

            ok, bgr = cv_cap.read()
            if not ok or bgr is None:
                with self._lock:
                    self.cam_status = "DISCONNECTED"
                cv_cap.release()
                cv_cap = None
                self._stop_event.wait(0.5)
                continue

            cv_fps_cnt += 1
            now = time.monotonic()
            with self._lock:
                self.cam_status = "CONNECTED"
                self.cam_error = ""
                if (now - cv_fps_t0) >= 1.0:
                    self.cam_fps = round(cv_fps_cnt / (now - cv_fps_t0), 1)
                    cv_fps_cnt = 0
                    cv_fps_t0 = now

            ok_enc, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            if ok_enc:
                self._process_raw_jpeg(enc.tobytes())

        if cv_cap is not None:
            cv_cap.release()

    def _yolo_loop(self) -> None:
        consec_errs = 0
        while not self._stop_event.is_set():
            item: tuple[Image.Image, int, int] | None = None
            with self._yolo_cond:
                self._yolo_cond.wait_for(
                    lambda: self._raw_yolo_slot is not None or self._stop_event.is_set(),
                    timeout=0.4,
                )
                if self._stop_event.is_set():
                    break
                if self._raw_yolo_slot is not None:
                    item = self._raw_yolo_slot
                    self._raw_yolo_slot = None

            if item is None:
                continue

            pil_for_yolo, img_w, _img_h = item
            with self._lock:
                yolo_on = bool(self.config.get("yolo_enabled", True))
                conf = float(self.config.get("confidence", 0.28))
                target_cls = str(self.config.get("target_class", "person"))
                is_yolo_drive = self.drive_mode == "yolo"

            if not yolo_on:
                with self._lock:
                    self.detections = []
                    self.target_det = None
                continue

            yolo_buf = BytesIO()
            pil_for_yolo.save(yolo_buf, format="JPEG", quality=85)
            jpg_bytes = yolo_buf.getvalue()

            if self.detector is None:
                try:
                    self.detector = ObjectDetection(confidence=conf)
                    consec_errs = 0
                except Exception:
                    self._stop_event.wait(0.35)
                    continue

            try:
                t0 = time.monotonic()
                raw = self.detector.detect(jpg_bytes, image_type="jpg", confidence=conf)
                ms = round((time.monotonic() - t0) * 1000.0, 1)
                det_raw = (raw or {}).get("detection", []) if isinstance(raw, dict) else []
                parsed_dets = []
                for d in det_raw[:10]:
                    raw_c = float(d.get("confidence", 0.0))
                    norm_c = round(raw_c / 100.0 if raw_c > 1.0 else raw_c, 3)
                    parsed_dets.append({
                        "label": str(d.get("class_name", "object")),
                        "confidence": norm_c,
                        "bbox": list(d.get("bounding_box_xyxy", [0, 0, 0, 0])),
                    })
                auto_cmd, tgt = decide_yolo_follow_cmd(parsed_dets, img_w, target_cls)
                consec_errs = 0

                with self._lock:
                    self.detections = parsed_dets
                    self.target_det = tgt
                    self.yolo_ms = ms
                    self.yolo_runs += 1
                    d_info = dict(self.depth_state)
                    avoid_t = float(self.config.get("nav_avoid_thresh", 0.66) or 0.66)
                    if tgt is not None:
                        self._last_target_seen_ts = time.monotonic()
                    seen_age = time.monotonic() - self._last_target_seen_ts

                if is_yolo_drive:
                    safe_cmd, safe_phase, _ = decide_yolo_follow_safe(
                        parsed_dets, img_w, self.cam_size[1] or 240, target_cls,
                        depth_info=d_info, avoid_thresh=avoid_t,
                    )
                    if safe_cmd == "stop" and tgt is None and seen_age < 0.70:
                        with self._lock:
                            self.nav_phase = "YOLO HOLD"
                    else:
                        with self._lock:
                            self.nav_phase = safe_phase
                        self._send_car_command(safe_cmd)
            except Exception as exc:
                consec_errs += 1
                logger.warning("YOLO detect error (%d): %s", consec_errs, exc)
                if consec_errs >= 3:
                    self.detector = None
                    consec_errs = 0
                self._stop_event.wait(0.2)

    def _nav_loop(self) -> None:
        """Runs Vision Auto-Pilot and Timed Route Patrol sequencer at 10 Hz."""
        while not self._stop_event.wait(0.10):
            now = time.monotonic()
            with self._lock:
                dmode = self.drive_mode
                dets = list(self.detections)
                img_w, img_h = (self.cam_size[0] or 320), (self.cam_size[1] or 240)
                target_cls = str(self.config.get("target_class", "person"))
                seen_age = now - self._last_target_seen_ts
                search_elapsed = now - self._nav_search_t0
                fwd_since = self._nav_fwd_since
                motion_sc = self._nav_motion_score
                unstick_until = self._nav_unstick_until
                esc_dir = self._nav_escape_dir
                esc_until = self._nav_escape_until
                d_on = bool(self.config.get("depth_enabled", True))
                d_info = dict(self.depth_state)
                d_fresh = d_on and d_info.get("ready") and (time.time() - float(d_info.get("ts", 0.0))) < 4.5
                if not d_fresh:
                    d_info["ready"] = False
                steps = list(self.route_steps)
                r_idx = self.route_idx
                r_loop = self.route_loop
                r_avoid = self.route_avoid
                r_paused = self.route_paused
                leg_t0 = self._route_leg_start_ts
                obs_paused = self._route_obs_paused
                avoid_t = float(self.config.get("nav_avoid_thresh", 0.66) or 0.66)
                roam_m = str(self.config.get("nav_roam_mode", "roam") or "roam")
                unstick_sec = max(0.8, min(3.0, float(self.config.get("nav_unstick_sec", 1.35) or 1.35)))

            if dmode == "autopilot":
                with self._lock:
                    dt_tick = max(0.05, min(0.35, now - self._nav_last_tick_ts))
                    self._nav_last_tick_ts = now
                    cur_bt_cmd = str(self.bt_state.get("last_command", "stop"))
                    self.nav_memory.update_motion(
                        cur_bt_cmd, dt_tick, motion_sc, cam_connected=(self.cam_status == "CONNECTED")
                    )

                if (
                    unstick_until <= now
                    and fwd_since > 0.0
                    and (now - fwd_since) >= unstick_sec
                    and motion_sc < 1.6
                    and self.cam_status == "CONNECTED"
                ):
                    unstick_until = now + 1.05
                    with self._lock:
                        self.nav_memory.mark_ahead_blocked(0.0, 1.1)
                        self._nav_stuck_count += 1
                        if abs(float(d_info.get("near_left", 0.0)) - float(d_info.get("near_right", 0.0))) >= 0.08:
                            esc_dir = "left" if float(d_info.get("near_left", 0.0)) <= float(d_info.get("near_right", 0.0)) else "right"
                        else:
                            esc_dir = "left" if (self._nav_stuck_count % 2 == 1) else "right"
                        self._nav_unstick_until = unstick_until
                        self._nav_escape_dir = esc_dir
                        self._nav_fwd_since = 0.0

                if esc_until <= now and d_info.get("ready") and (
                    d_info.get("wall_trap") or d_info.get("best_dir") == "blocked" or float(d_info.get("near_center", 0.0)) >= max(0.50, avoid_t + 0.04)
                ):
                    with self._lock:
                        self.nav_memory.mark_ahead_blocked(0.0, 1.35)
                        esc_dir = "left" if float(d_info.get("near_left", 0.0)) <= float(d_info.get("near_right", 0.0)) else "right"
                        esc_until = now + 0.90
                        self._nav_escape_dir = esc_dir
                        self._nav_escape_until = esc_until

                with self._lock:
                    mem_ref = self.nav_memory
                cmd, phase, _tgt = decide_autopilot_step(
                    dets,
                    img_w=img_w,
                    img_h=img_h,
                    target_class=target_cls,
                    search_elapsed=search_elapsed,
                    target_seen_age=seen_age,
                    unstick_rem=max(0.0, unstick_until - now),
                    depth_info=d_info,
                    escape_dir=esc_dir,
                    escape_rem=max(0.0, esc_until - now),
                    avoid_thresh=avoid_t,
                    roam_mode=roam_m,
                    nav_memory=mem_ref,
                )
                # Dynamic speed control over existing 9600-baud Bluetooth link
                spd_scale = 1.0
                if d_info.get("ready"):
                    _, _, spd_scale = self.nav_memory.score_sectors(list(d_info.get("sectors", [0.3] * 5)), avoid_t)
                eff_cmd = cmd
                if cmd == "forward" and spd_scale < 0.85:
                    duty_phase = (now % 0.50) / 0.50
                    if duty_phase > spd_scale:
                        eff_cmd = "stop"
                with self._lock:
                    self.nav_phase = phase
                    self.nav_speed_pct = int(round(spd_scale * 100.0))
                self._send_car_command(eff_cmd)
                continue

            if dmode == "route":
                if not steps:
                    with self._lock:
                        self.drive_mode = "manual"
                        self.auto_mode = False
                        self.route_paused = False
                        self.nav_phase = "ROUTE EMPTY"
                    self._send_car_command("stop", force=True)
                    continue

                if r_paused:
                    with self._lock:
                        self.nav_phase = f"RTE {r_idx + 1}/{len(steps)} PAUSED"
                    self._send_car_command("stop")
                    continue

                if r_idx >= len(steps):
                    if r_loop:
                        r_idx = 0
                    else:
                        with self._lock:
                            self.drive_mode = "manual"
                            self.auto_mode = False
                            self.route_paused = False
                            self.route_idx = 0
                            self.nav_phase = "ROUTE DONE"
                        self._send_car_command("stop", force=True)
                        continue

                leg = steps[r_idx]
                leg_cmd = str(leg.get("cmd", "stop"))
                leg_dur = float(leg.get("dur", 0.8))

                blocked = False
                if r_avoid and leg_cmd == "forward":
                    if d_info.get("ready") and (d_info.get("wall_trap") or float(d_info.get("near_center", 0.0)) >= max(0.55, avoid_t + 0.06)):
                        blocked = True
                    if not blocked:
                        for d in dets:
                            cx, area = _bbox_metrics(d, img_w, img_h)
                            if area >= 0.30 and 0.24 <= cx <= 0.76:
                                blocked = True
                                break

                if blocked:
                    with self._lock:
                        if not self._route_obs_paused:
                            self._route_obs_paused = True
                            self._route_leg_elapsed_saved = max(0.0, now - leg_t0)
                        self.nav_phase = f"RTE {r_idx + 1}/{len(steps)} OBS"
                    self._send_car_command("stop")
                    continue

                if obs_paused:
                    with self._lock:
                        self._route_leg_start_ts = now - self._route_leg_elapsed_saved
                        leg_t0 = self._route_leg_start_ts
                        self._route_obs_paused = False

                if leg_t0 <= 0.0:
                    leg_t0 = now
                    with self._lock:
                        self._route_leg_start_ts = now
                        r_preset_now = self.route_preset
                    if r_preset_now == "plant_scout" and leg_cmd == "stop" and self._last_scout_step_key != (r_idx, leg_t0):
                        self._last_scout_step_key = (r_idx, leg_t0)
                        threading.Thread(target=self.scan_plant, kwargs={"payload": {}}, name="plant-scout-auto", daemon=True).start()

                elapsed = now - leg_t0
                if elapsed >= leg_dur:
                    nxt_idx = r_idx + 1
                    if nxt_idx >= len(steps):
                        if r_loop:
                            nxt_idx = 0
                        else:
                            with self._lock:
                                self.drive_mode = "manual"
                                self.auto_mode = False
                                self.route_idx = 0
                                self.nav_phase = "ROUTE DONE"
                            self._send_car_command("stop", force=True)
                            continue
                    with self._lock:
                        self.route_idx = nxt_idx
                        self._route_leg_start_ts = now
                        self.nav_phase = f"RTE {nxt_idx + 1}/{len(steps)} {steps[nxt_idx]['cmd'].upper()}"
                    self._send_car_command(str(steps[nxt_idx]["cmd"]), force=True)
                else:
                    rem = max(0.0, leg_dur - elapsed)
                    with self._lock:
                        self.route_idx = r_idx
                        self.nav_phase = f"RTE {r_idx + 1}/{len(steps)} {rem:.1f}S"
                    self._send_car_command(leg_cmd)

    def _apply_joy_csv(self, csv_text: Any) -> int:
        parsed = parse_joy_csv(str(csv_text or ""))
        if not parsed:
            return self.tft_bad_frames

        nx, ny = normalize_stick(
            parsed["raw_x"], parsed["raw_y"],
            parsed["center_x"], parsed["center_y"], parsed["flags"],
        )
        cmd_to_send: str | None = None
        now = time.monotonic()

        with self._lock:
            self.mcu_connected = True
            self.tft_flush_ms = parsed["flush_ms"]
            self.tft_fps = round(parsed["tft_fps_x10"] / 10.0, 1)
            self.tft_frames_mcu = parsed["frames_rx"]
            self.tft_bad_frames = parsed["bad_frames"]
            bad = self.tft_bad_frames
            self.joystick.update({
                "raw_x": parsed["raw_x"],
                "raw_y": parsed["raw_y"],
                "sw_down": parsed["sw_down"],
                "center_x": parsed["center_x"],
                "center_y": parsed["center_y"],
                "flags": parsed["flags"],
                "norm_x": round(nx, 2),
                "norm_y": round(ny, 2),
            })
            if not self.auto_mode and now > self._manual_override_until:
                cmd_to_send = joystick_to_car_cmd(nx, ny)

        if cmd_to_send is not None:
            self._send_car_command(cmd_to_send)

        return bad

    def _push_hud(self) -> None:
        with self._lock:
            mode_map = {"manual": 0, "yolo": 1, "autopilot": 2, "route": 3}
            am = mode_map.get(self.drive_mode, 0)
            cam_ok = 1 if self.cam_status == "CONNECTED" else 0
            bt_ok = 1 if self.bt_state.get("status") == "CONNECTED" else 0
            cmd_txt = str(self.bt_state.get("last_command", "stop")).upper()[:10]
            now_m = time.monotonic()
            if now_m < self._plant_hud_until and self.plant_state.get("has_plant"):
                p_name = str(self.plant_state.get("plant", "PLANT")).split()[0].upper()[:7]
                p_verd = str(self.plant_state.get("verdict", "GOOD"))[:4]
                p_conf = int(self.plant_state.get("confidence", 0) or 0)
                yolo_txt = f"{p_name}:{p_verd} {p_conf}%"[:18]
            elif self.drive_mode in ("autopilot", "route"):
                yolo_txt = self.nav_phase[:18]
            elif self.target_det:
                c0 = float(self.target_det.get("confidence", 0.0))
                pct = int(round(c0 if c0 > 1.0 else c0 * 100.0))
                yolo_txt = f"{self.target_det['label'].upper()} {pct}%"[:18]
            elif self.detections:
                d0 = self.detections[0]
                c0 = float(d0.get("confidence", 0.0))
                pct = int(round(c0 if c0 > 1.0 else c0 * 100.0))
                yolo_txt = f"{d0['label'].upper()} {pct}%"[:18]
            elif cam_ok:
                sens = self.sensors_state
                if sens.get("online") and (int(time.monotonic() / 3.0) % 2 == 1):
                    t_txt = f"{float(sens['temp_c']):.0f}C" if sens.get("temp_c") is not None else "--C"
                    h_txt = f"{float(sens['hum']):.0f}%" if sens.get("hum") is not None else "--%"
                    s_pct = int(sens.get("soil_pct", 0) or 0)
                    yolo_txt = f"SOIL DRY {s_pct}%!" if sens.get("soil_dry") else f"T{t_txt} H{h_txt} S{s_pct}%"
                else:
                    yolo_txt = f"YOLO 24/7 {self.yolo_runs % 100}" if self.config.get("yolo_enabled", True) else "YOLO OFF"
            else:
                sens = self.sensors_state
                if sens.get("online"):
                    s_pct = int(sens.get("soil_pct", 0) or 0)
                    t_txt = f"{float(sens['temp_c']):.0f}C" if sens.get("temp_c") is not None else "--"
                    yolo_txt = f"T{t_txt} SOIL {s_pct}%"[:18]
                else:
                    yolo_txt = f"RTSP {self.cam_status}"[:18]

        sig = f"{am}|{cam_ok}|{bt_ok}|{cmd_txt}|{yolo_txt}"
        if sig != self._last_hud_sig:
            Bridge.notify("hud", am, cam_ok, bt_ok, cmd_txt, yolo_txt)
            self._last_hud_sig = sig

    def _tft_loop(self) -> None:
        displayed = bytearray(TFT_W * TFT_H)
        prev_rgb_arr: np.ndarray | None = None
        pal_sent = False
        has_keyframe = False
        frames_since_key = 0
        interlace_field = 0
        last_bad = -1
        pkt_seq = 0
        last_tft_seq = -1
        last_depth_mt = -1
        last_dmode = ""
        last_joy_poll_ts = 0.0
        last_align_sent = None

        while not self._stop_event.is_set():
            pil_img: Image.Image | None = None
            with self._tft_cond:
                self._tft_cond.wait_for(
                    lambda: self._tft_seq != last_tft_seq or self._stop_event.is_set(),
                    timeout=0.03,
                )
                if self._stop_event.is_set():
                    break
                if self._tft_seq != last_tft_seq:
                    last_tft_seq = self._tft_seq
                    pil_img = self._latest_tft_pil

            with self._lock:
                fit_mode = str(self.config.get("fit_mode", "fit"))
                use_dither = bool(self.config.get("dither", True))
                align_deg = int(self.config.get("tft_align_deg", 0))
                dmode = self.drive_mode
                is_manual_tft = (dmode == "manual")
                is_midas_tft = (dmode == "autopilot")

            try:
                if not pal_sent:
                    for c_idx in range(4):
                        Bridge.notify("p", c_idx, PAL_BYTES[c_idx * 128 : (c_idx + 1) * 128])
                    pal_sent = True

                if align_deg != last_align_sent or dmode != last_dmode:
                    if align_deg != last_align_sent:
                        Bridge.notify("align", align_deg)
                        last_align_sent = align_deg
                    last_dmode = dmode
                    last_depth_mt = -1
                    prev_rgb_arr = None
                    has_keyframe = False

                self._push_hud()

                # Manual = live camera FPV; Autopilot = live MiDaS depth heatmap; YOLO/Route = HUD only.
                if is_midas_tft:
                    pil_img = None
                    try:
                        if HOST_DEPTH_PATH.exists():
                            mt = HOST_DEPTH_PATH.stat().st_mtime_ns
                            if mt != last_depth_mt or not has_keyframe:
                                raw = HOST_DEPTH_PATH.read_bytes()
                                if raw.startswith(b"\xff\xd8"):
                                    pil_img = Image.open(BytesIO(raw)).convert("RGB")
                                    last_depth_mt = mt
                    except Exception:
                        pil_img = None
                elif not is_manual_tft:
                    prev_rgb_arr = None
                    has_keyframe = False
                    self._poll_host_cam_frame(last_host_seq=0, read_frame=False)
                    now_p = time.monotonic()
                    if (now_p - last_joy_poll_ts) >= 0.045:
                        last_joy_poll_ts = now_p
                        resp = Bridge.call("joy_poll", timeout=0.6)
                        self._apply_joy_csv(resp)
                    continue

                if pil_img is not None:
                    cur_idx, prev_rgb_arr = quantize_smooth_tft_indices(
                        pil_img,
                        fit_mode=fit_mode,
                        use_dither=use_dither,
                        prev_rgb_arr=prev_rgb_arr,
                        align_deg=align_deg,
                    )
                    force_key = (not has_keyframe) or (frames_since_key >= 140)
                    comp_bytes, mode_flags, detail_name = encode_tft_frame(
                        cur_idx, displayed, force_keyframe=force_key, interlace_field=interlace_field
                    )
                    if mode_flags & MODE_INTERLACE:
                        interlace_field ^= 1
                    if comp_bytes:
                        total_len = len(comp_bytes)
                        for off in range(0, total_len, CHUNK_BYTES):
                            Bridge.notify("c", off, comp_bytes[off : off + CHUNK_BYTES])
                        pkt_seq = (pkt_seq + 1) & 0x7FFFFFFF or 1
                        resp = Bridge.call("x", pkt_seq, total_len, mode_flags, timeout=2.0)
                        bad = self._apply_joy_csv(resp)
                        if bad != last_bad:
                            last_bad = bad
                            has_keyframe = False
                        else:
                            has_keyframe = True
                            frames_since_key = 0 if force_key else (frames_since_key + 1)
                        with self._lock:
                            self.tft_frames_sent += 1
                            self.wire_bytes_last = total_len
                            self.detail_mode = detail_name
                            self.last_bridge_error = ""
                    else:
                        now_p = time.monotonic()
                        if (now_p - last_joy_poll_ts) >= 0.045:
                            last_joy_poll_ts = now_p
                            resp = Bridge.call("joy_poll", timeout=0.6)
                            self._apply_joy_csv(resp)
                else:
                    self._poll_host_cam_frame(last_host_seq=0, read_frame=False)
                    now_p = time.monotonic()
                    if (now_p - last_joy_poll_ts) >= 0.045:
                        last_joy_poll_ts = now_p
                        resp = Bridge.call("joy_poll", timeout=0.6)
                        self._apply_joy_csv(resp)
            except Exception as exc:
                with self._lock:
                    self.last_bridge_error = str(exc)[:80]
                pal_sent = False
                last_align_sent = None
                has_keyframe = False
                self._last_hud_sig = ""
                self._stop_event.wait(0.25)

    def _web_state_loop(self) -> None:
        while not self._stop_event.wait(0.18):
            if self._ui is not None and self._ws_clients:
                try:
                    self._ui.send_message("state", self.snapshot())
                except Exception:
                    pass

    # ---- MCU Bridge Callbacks ----

    def on_sw_click(self, _rx: int, _ry: int) -> None:
        with self._lock:
            self.auto_mode = False
            self.drive_mode = "manual"
            self.nav_phase = "ESTOP"
            self._manual_override_cmd = "stop"
            self._manual_override_until = 0.0
        self._send_car_command("stop", force=True)

    def on_mode_toggle(self, auto_mode: int) -> None:
        m_val = int(auto_mode)
        with self._lock:
            if m_val <= 0:
                self.drive_mode = "manual"
                self.auto_mode = False
                self.nav_phase = "IDLE"
            elif m_val == 1:
                self.drive_mode = "yolo"
                self.auto_mode = True
                self.nav_phase = "YOLO TRACK"
            else:
                self.drive_mode = "autopilot"
                self.auto_mode = True
                self.nav_phase = "SCAN FWD"
                self._nav_search_t0 = time.monotonic()
            self._manual_override_cmd = None
            self._manual_override_until = 0.0
        self._send_car_command("stop", force=True)

    def on_joy_edge(self, sw_down: int, raw_x: int, raw_y: int) -> None:
        with self._lock:
            self.joystick["sw_down"] = int(bool(sw_down))
            self.joystick["raw_x"] = int(raw_x)
            self.joystick["raw_y"] = int(raw_y)
            self.mcu_connected = True

    def on_d3_msg(self, preset_idx: int = 0) -> None:
        idx = int(preset_idx) % len(D3_TFT_PRESETS)
        with self._lock:
            self.tft_d3_count += 1
            self.tft_message = D3_TFT_PRESETS[idx]
        self._push_hud()
        if self._ui is not None:
            try:
                self._ui.send_message("state", self.snapshot())
            except Exception:
                pass

    def set_tft_message(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        raw = str((payload or {}).get("message", "") or "").strip()[:26]
        with self._lock:
            self.tft_message = raw
        Bridge.notify("msg", raw)
        self._push_hud()
        return {"ok": True, "message": raw}

    def on_d3_ai(self, _arg: int = 1) -> None:
        if self._llm_lock.locked():
            self.set_tft_message({"message": "AI: BUSY..."})
            return
        with self._lock:
            self.tft_d3_count += 1
            self.tft_message = "AI: THINKING..."
        self._push_hud()
        if self._ui is not None:
            try:
                self._ui.send_message("state", self.snapshot())
            except Exception:
                pass

        def _run_d3_ai() -> None:
            res = self.ask_rover_llm(
                question="Give a very short rover & plant status summary in 4 words."
            )
            reply = str((res.get("llm") or {}).get("reply") or "").strip()
            ascii_txt = re.sub(r"[^\x20-\x7E]+", " ", reply)
            ascii_txt = re.sub(r"\s+", " ", ascii_txt).strip()
            if not ascii_txt:
                ascii_txt = "AI: READY (CHECK UI)"
            self.set_tft_message({"message": ascii_txt[:26]})

        threading.Thread(target=_run_d3_ai, name="d3-ai-btn", daemon=True).start()

    # ---- Web UI / REST Controls ----

    def manual_command(self, cmd: str, hold_sec: float = 0.55) -> dict[str, Any]:
        c = str(cmd or "stop").strip().lower()
        if c not in CAR_COMMANDS:
            raise ValueError(f"Unsupported command '{cmd}'")
        with self._lock:
            self.auto_mode = False
            self.drive_mode = "manual"
            if not self.route_recording:
                self.nav_phase = "MANUAL"
            if c == "stop":
                self._manual_override_cmd = None
                self._manual_override_until = 0.0
            else:
                self._manual_override_cmd = c
                self._manual_override_until = time.monotonic() + hold_sec
        res = self._send_car_command(c, force=True)
        self._push_hud()
        return res

    def set_mode(self, auto_mode: bool) -> dict[str, Any]:
        return self.set_nav_mode("autopilot" if auto_mode else "manual")

    def set_nav_mode(self, mode: str) -> dict[str, Any]:
        m = str(mode or "manual").strip().lower()
        if m not in DRIVE_MODES:
            raise ValueError(f"Unsupported drive mode '{mode}'")
        now = time.monotonic()
        with self._lock:
            self.drive_mode = m
            self.auto_mode = (m != "manual")
            self.route_recording = False
            self._manual_override_cmd = None
            self._manual_override_until = 0.0
            self._nav_unstick_until = 0.0
            self._nav_fwd_since = 0.0
            self._route_obs_paused = False
            if m == "manual":
                self.nav_phase = "IDLE"
            elif m == "yolo":
                self.nav_phase = "YOLO TRACK"
            elif m == "autopilot":
                self.nav_phase = "SCAN FWD"
                self._nav_search_t0 = now
            elif m == "route":
                self.route_idx = 0
                self.route_paused = False
                self._route_leg_start_ts = now
                self.nav_phase = f"RTE 1/{max(1, len(self.route_steps))}"
        self._send_car_command("stop", force=True)
        self._push_hud()
        return {"ok": True, "drive_mode": self.drive_mode, "auto_mode": self.auto_mode, "nav_phase": self.nav_phase}

    def set_route(self, payload: dict[str, Any]) -> dict[str, Any]:
        preset = str(payload.get("preset", "")).strip().lower()
        now = time.monotonic()
        with self._lock:
            if preset and preset in NAV_ROUTE_PRESETS:
                self.route_steps = [dict(s) for s in NAV_ROUTE_PRESETS[preset]]
                self.route_preset = preset
            elif "steps" in payload and isinstance(payload["steps"], list):
                self.route_steps = sanitize_route_steps(payload["steps"])
                self.route_preset = "custom"
            if "loop" in payload:
                self.route_loop = bool(payload["loop"])
            if "avoid" in payload:
                self.route_avoid = bool(payload["avoid"])
            start = payload.get("start")
            if start is True:
                self.route_recording = False
                self.route_paused = False
                self.drive_mode = "route"
                self.auto_mode = True
                self.route_idx = 0
                self._route_leg_start_ts = now
                self._route_obs_paused = False
                self.nav_phase = f"RTE 1/{max(1, len(self.route_steps))}"
            elif start is False:
                if self.drive_mode == "route":
                    self.drive_mode = "manual"
                    self.auto_mode = False
                    self.route_paused = False
                    self.nav_phase = "IDLE"
        if start is True or start is False:
            self._send_car_command("stop", force=True)
            self._push_hud()
        return {"ok": True, "nav": self._nav_snapshot()}

    def pause_route(self, paused: bool | None = None) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            if self.drive_mode != "route":
                return {"ok": False, "error": "Not in route mode", "nav": self._nav_snapshot()}
            target_pause = (not self.route_paused) if paused is None else bool(paused)
            if target_pause and not self.route_paused:
                self._route_leg_elapsed_saved = max(0.0, now - self._route_leg_start_ts) if self._route_leg_start_ts > 0.0 else 0.0
                self.route_paused = True
                self.nav_phase = f"RTE {self.route_idx + 1}/{max(1, len(self.route_steps))} PAUSED"
            elif (not target_pause) and self.route_paused:
                self._route_leg_start_ts = now - self._route_leg_elapsed_saved
                self.route_paused = False
                self.nav_phase = f"RTE {self.route_idx + 1}/{max(1, len(self.route_steps))}"
        if self.route_paused:
            self._send_car_command("stop", force=True)
        self._push_hud()
        return {"ok": True, "nav": self._nav_snapshot()}

    def update_nav_config(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if "avoid_thresh" in payload:
                self.config["nav_avoid_thresh"] = round(max(0.45, min(0.88, float(payload["avoid_thresh"]))), 2)
            if "roam_mode" in payload and str(payload["roam_mode"]).strip().lower() in ("roam", "hold"):
                self.config["nav_roam_mode"] = str(payload["roam_mode"]).strip().lower()
            if "unstick_sec" in payload:
                self.config["nav_unstick_sec"] = round(max(0.8, min(3.0, float(payload["unstick_sec"]))), 2)
            if "target_class" in payload:
                self.config["target_class"] = str(payload["target_class"]).strip() or "person"
            if "depth_enabled" in payload:
                self.config["depth_enabled"] = bool(payload["depth_enabled"])
        self._save_config()
        return {"ok": True, "nav": self._nav_snapshot()}

    def set_recording(self, recording: bool) -> dict[str, Any]:
        rec = bool(recording)
        now = time.monotonic()
        with self._lock:
            if rec:
                self.drive_mode = "manual"
                self.auto_mode = False
                self.route_steps = []
                self.route_preset = "recorded"
                self.route_recording = True
                self._rec_last_cmd = "stop"
                self._rec_last_ts = now
                self.nav_phase = "REC ROUTE"
            else:
                if self.route_recording:
                    dur = round(now - self._rec_last_ts, 2)
                    if self._rec_last_ts > 0.0 and dur >= 0.12 and self._rec_last_cmd != "stop":
                        self.route_steps.append({"cmd": self._rec_last_cmd, "dur": min(15.0, dur)})
                self.route_recording = False
                self.nav_phase = f"REC {len(self.route_steps)} LEGS"
        self._send_car_command("stop", force=True)
        self._push_hud()
        return {"ok": True, "nav": self._nav_snapshot()}

    def set_nav_goal(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        p = payload or {}
        with self._lock:
            if p.get("clear"):
                self.nav_memory.clear_goal()
            else:
                gx = float(p.get("x", 12.0))
                gy = float(p.get("y", 18.0))
                self.nav_memory.set_goal(gx, gy)
        return {"ok": True, "nav": self._nav_snapshot()}

    def reset_nav_memory(self) -> dict[str, Any]:
        with self._lock:
            self.nav_memory.reset()
        return {"ok": True, "nav": self._nav_snapshot()}

    def _nav_snapshot(self) -> dict[str, Any]:
        steps = list(self.route_steps)
        total_sec = round(sum(float(s.get("dur", 0.0)) for s in steps), 2)
        idx = self.route_idx
        leg_dur = float(steps[idx].get("dur", 0.0)) if 0 <= idx < len(steps) else 0.0
        now = time.monotonic()
        if self.drive_mode == "route" and 0 <= idx < len(steps):
            if self.route_paused or self._route_obs_paused:
                leg_el = min(leg_dur, max(0.0, self._route_leg_elapsed_saved))
            elif self._route_leg_start_ts > 0.0:
                leg_el = min(leg_dur, max(0.0, now - self._route_leg_start_ts))
            else:
                leg_el = 0.0
            done_sec = sum(float(steps[i].get("dur", 0.0)) for i in range(idx)) + leg_el
        else:
            leg_el = 0.0
            done_sec = 0.0
        prog_pct = int(round((done_sec / total_sec) * 100.0)) if total_sec > 0.0 else 0
        return {
            "drive_mode": self.drive_mode,
            "phase": self.nav_phase,
            "motion_score": round(self._nav_motion_score, 2),
            "speed_pct": self.nav_speed_pct,
            "route_preset": self.route_preset,
            "route_idx": idx,
            "route_loop": self.route_loop,
            "route_avoid": self.route_avoid,
            "route_paused": self.route_paused,
            "route_obs_paused": self._route_obs_paused,
            "route_recording": self.route_recording,
            "route_steps": steps,
            "route_total_sec": total_sec,
            "leg_elapsed_sec": round(leg_el, 2),
            "leg_dur_sec": round(leg_dur, 2),
            "route_progress_pct": max(0, min(100, prog_pct)),
            "avoid_thresh": float(self.config.get("nav_avoid_thresh", 0.66) or 0.66),
            "roam_mode": str(self.config.get("nav_roam_mode", "roam") or "roam"),
            "unstick_sec": float(self.config.get("nav_unstick_sec", 1.35) or 1.35),
            "stuck_recoveries": self._nav_stuck_count,
            "last_escape_dir": self._nav_escape_dir,
            "memory": self.nav_memory.snapshot(),
            "presets": list(NAV_ROUTE_PRESETS.keys()),
        }

    def update_config(self, payload: dict[str, Any]) -> dict[str, Any]:
        rtsp_changed = False
        depth_cfg_changed = False
        sensors_cfg_changed = False
        with self._lock:
            if "lang" in payload and str(payload["lang"]).strip().lower() in SUPPORTED_LANGS:
                self.config["lang"] = str(payload["lang"]).strip().lower()
            if "rtsp_url" in payload and str(payload["rtsp_url"]).strip():
                nu = str(payload["rtsp_url"]).strip()
                if nu != self.config["rtsp_url"]:
                    self.config["rtsp_url"] = nu
                    rtsp_changed = True
            if "rotation" in payload:
                nr = int(payload["rotation"]) % 360
                if nr != self.config.get("rotation"):
                    depth_cfg_changed = True
                self.config["rotation"] = nr
            if "tft_align_deg" in payload:
                self.config["tft_align_deg"] = max(-180, min(180, int(payload["tft_align_deg"])))
            if "fit_mode" in payload and payload["fit_mode"] in ("fit", "contain"):
                self.config["fit_mode"] = str(payload["fit_mode"])
            if "dither" in payload:
                self.config["dither"] = bool(payload["dither"])
            if "yolo_enabled" in payload:
                self.config["yolo_enabled"] = bool(payload["yolo_enabled"])
            if "depth_enabled" in payload:
                nd = bool(payload["depth_enabled"])
                if nd != self.config.get("depth_enabled", True):
                    depth_cfg_changed = True
                self.config["depth_enabled"] = nd
            if "target_class" in payload:
                self.config["target_class"] = str(payload["target_class"]).strip() or "person"
            if "confidence" in payload:
                val = max(0.1, min(0.95, float(payload["confidence"])))
                self.config["confidence"] = round(val, 2)
                if self.detector is not None:
                    self.detector.confidence = val
            if "bt_pin" in payload and str(payload["bt_pin"]).strip():
                self.config["bt_pin"] = str(payload["bt_pin"]).strip()
            for skey in ("esp_url", "esp_serial"):
                if skey in payload:
                    self.config[skey] = str(payload[skey] or "").strip()
                    self.sensors_state[skey] = self.config[skey]
                    sensors_cfg_changed = True
            if "ble_sensors" in payload:
                self.config["ble_sensors"] = bool(payload["ble_sensors"])
                self.sensors_state["ble_sensors"] = self.config["ble_sensors"]
                sensors_cfg_changed = True
            for ikey, lo, hi in (("soil_dry_raw", 0, 4095), ("soil_wet_raw", 0, 4095), ("soil_alert_pct", 1, 99)):
                if ikey in payload:
                    v = max(lo, min(hi, int(payload[ikey] or 0)))
                    self.config[ikey] = v
                    self.sensors_state[ikey] = v
                    sensors_cfg_changed = True
            plant_cfg_changed = False
            if "plant_watch" in payload:
                self.config["plant_watch"] = bool(payload["plant_watch"])
                self.plant_state["watch"] = self.config["plant_watch"]
                plant_cfg_changed = True
            if "plant_pack" in payload and payload["plant_pack"] in ("all", "frey", "agrivision", "plantvillage"):
                self.config["plant_pack"] = str(payload["plant_pack"])
                self.plant_state["pack"] = self.config["plant_pack"]
                plant_cfg_changed = True
            if "plant_conf" in payload:
                pc = round(max(0.1, min(0.95, float(payload["plant_conf"]))), 2)
                self.config["plant_conf"] = pc
                self.plant_state["conf"] = pc
                plant_cfg_changed = True
            if "low_bw_mode" in payload:
                self.config["low_bw_mode"] = bool(payload["low_bw_mode"])
            cfg = dict(self.config)
        self._save_config()
        if rtsp_changed:
            self._host_rpc({"op": "set_rtsp", "url": cfg["rtsp_url"]})
        if depth_cfg_changed:
            self._host_rpc({
                "op": "set_depth",
                "rotation": cfg["rotation"],
                "enabled": cfg.get("depth_enabled", True),
            })
        if sensors_cfg_changed:
            self._host_rpc({
                "op": "set_sensors",
                "esp_url": cfg.get("esp_url", ""),
                "esp_serial": cfg.get("esp_serial", "auto"),
                "ble_sensors": bool(cfg.get("ble_sensors", True)),
                "soil_dry_raw": int(cfg.get("soil_dry_raw", 0) or 0),
                "soil_wet_raw": int(cfg.get("soil_wet_raw", 0) or 0),
                "soil_alert_pct": int(cfg.get("soil_alert_pct", 30) or 30),
            })
        if plant_cfg_changed or depth_cfg_changed or ("lang" in payload):
            self._host_rpc({
                "op": "set_plant",
                "rotation": cfg["rotation"],
                "watch": bool(cfg.get("plant_watch", False)),
                "pack": str(cfg.get("plant_pack", "all")),
                "conf": float(cfg.get("plant_conf", 0.25) or 0.25),
                "lang": str(cfg.get("lang", "en")),
            })
        return {"ok": True, "config": cfg, "sensors": self.sensors_snapshot(), "plant": self.plant_snapshot()}

    def bt_scan(self) -> dict[str, Any]:
        resp = self._host_rpc({"op": "bt_scan", "timeout": 4.0}, timeout=8.0)
        if resp and "devices" in resp:
            with self._lock:
                self.bt_state["devices"] = resp["devices"]
            return {"ok": True, "devices": resp["devices"]}
        return {"ok": False, "error": "Host BT agent offline", "devices": []}

    def bt_connect(self, target: str, pin: str = "1234", channel: int = 1) -> dict[str, Any]:
        tgt = str(target or "").strip()
        if not tgt:
            raise ValueError("Missing Bluetooth MAC or Serial path")
        with self._lock:
            self.config["bt_target"] = tgt
            self.config["bt_pin"] = pin or self.config.get("bt_pin", "1234")
            p = self.config["bt_pin"]
        self._save_config()
        resp = self._host_rpc({"op": "bt_connect", "target": tgt, "pin": p, "channel": int(channel)}, timeout=10.0)
        if resp and isinstance(resp.get("bt"), dict):
            with self._lock:
                self.bt_state.update(resp["bt"])
            return {"ok": bool(resp.get("ok")), "bt": dict(self.bt_state)}
        return {"ok": False, "error": "Host BT agent offline"}

    def bt_disconnect(self) -> dict[str, Any]:
        resp = self._host_rpc({"op": "bt_disconnect"}, timeout=2.0)
        if resp and isinstance(resp.get("bt"), dict):
            with self._lock:
                self.bt_state.update(resp["bt"])
            return {"ok": True, "bt": dict(self.bt_state)}
        return {"ok": False, "error": "Host BT agent offline"}

    def joy_action(self, action: str) -> dict[str, Any]:
        act = str(action or "").strip().lower()
        if act not in JOY_ACTIONS:
            raise ValueError(f"Unsupported joy action '{action}'")
        ok = bool(Bridge.call("joy_act", JOY_ACTIONS[act], timeout=1.5))
        return {"ok": ok, "action": act}

    def ingest_sensors(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict) or not any(
            k in payload for k in ("temp_c", "hum", "soil_pct", "soil_raw")
        ):
            raise ValueError("Missing DHT11 or HW-103 sensor fields")

        resp = self._host_rpc(
            {"op": "sensor_ingest", "data": payload, "source": "wifi_http"}, timeout=0.6
        )
        now = time.time()
        with self._lock:
            self._sensors_direct_ts = now
            if resp and isinstance(resp.get("sensors"), dict):
                self.sensors_state.update(resp["sensors"])
            else:
                dry_r = int(self.config.get("soil_dry_raw", 0) or 0)
                wet_r = int(self.config.get("soil_wet_raw", 0) or 0)
                alert_p = max(1, min(99, int(self.config.get("soil_alert_pct", 30) or 30)))
                soil_raw = max(0, min(4095, int(round(float(payload.get("soil_raw", 0) or 0)))))
                eff_dry = dry_r if dry_r > 0 else 3850
                eff_wet = wet_r if wet_r > 0 else 1400
                if (dry_r > 0 or wet_r > 0) and abs(eff_dry - eff_wet) >= 50 and soil_raw > 0:
                    pct = int(round((eff_dry - soil_raw) * 100.0 / float(eff_dry - eff_wet)))
                else:
                    pct = int(round(float(payload.get("soil_pct", 0) or 0)))
                pct = max(0, min(100, pct))
                soil_dry = bool(payload.get("soil_dry", False)) or (pct <= alert_p)
                dht_ok = bool(payload.get("dht_ok", payload.get("temp_c") is not None))
                self.sensors_state.update({
                    "online": True,
                    "node": str(payload.get("node", "esp32-env-1"))[:32],
                    "source": str(payload.get("source") or "wifi_http")[:24],
                    "temp_c": round(float(payload["temp_c"]), 1) if dht_ok and payload.get("temp_c") is not None else None,
                    "hum": round(float(payload["hum"]), 1) if dht_ok and payload.get("hum") is not None else None,
                    "heat_index_c": round(float(payload["heat_index_c"]), 1) if dht_ok and payload.get("heat_index_c") is not None else None,
                    "dht_ok": dht_ok,
                    "soil_raw": soil_raw,
                    "soil_pct": pct,
                    "soil_dry": soil_dry,
                    "soil_state": "DRY" if pct <= alert_p else ("WET" if pct >= 75 else "MOIST"),
                    "soil_do": int(payload.get("soil_do", -1) or -1),
                    "rssi": int(payload.get("rssi", 0) or 0),
                    "ip": str(payload.get("ip", ""))[:40],
                    "seq": int(payload.get("seq", 0) or 0),
                    "btn_msg": int(payload.get("btn_msg", payload.get("btn_frey", 0)) or 0),
                    "uptime_s": int(payload.get("uptime_s", 0) or 0),
                    "packets": int(self.sensors_state.get("packets", 0) or 0) + 1,
                    "ts": round(now, 2),
                    "age_sec": 0.0,
                    "error": "",
                })
            bf = int(self.sensors_state.get("btn_msg", self.sensors_state.get("btn_frey", 0)) or 0)
            trigger_btn = False
            if bf > self._last_esp_btn_msg:
                self._last_esp_btn_msg = bf
                trigger_btn = True
            elif bf < self._last_esp_btn_msg:
                self._last_esp_btn_msg = bf
        if trigger_btn:
            self.set_tft_message({"message": f"ESP32 MSG #{self._last_esp_btn_msg}"})
        return {"ok": True, "sensors": self.sensors_snapshot()}

    def plant_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self.plant_state)

    def scan_plant(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        p = payload or {}
        upload_name = ""
        img_b64 = str(p.get("image_b64") or "").strip()
        if img_b64:
            if "," in img_b64 and img_b64.startswith("data:"):
                img_b64 = img_b64.split(",", 1)[1]
            raw = base64.b64decode(img_b64)
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            HOST_PLANT_UPLOAD_PATH.write_bytes(raw)
            upload_name = HOST_PLANT_UPLOAD_PATH.name

        resp = self._host_rpc({"op": "plant_scan", "upload_path": upload_name}, timeout=22.0)
        if not resp or not resp.get("ok"):
            err = (resp or {}).get("error") or "Host plant classifier offline (or camera frame unavailable)"
            with self._lock:
                self.plant_state["error"] = str(err)
            return {"ok": False, "error": str(err), "plant": self.plant_snapshot()}

        with self._lock:
            self.plant_state.update(resp)
            if resp.get("has_plant"):
                self._plant_hud_until = time.monotonic() + 7.5
                if resp.get("causal_code"):
                    self.nav_memory.stamp_health(
                        resp.get("causal_code", ""),
                        soil_pct=self.sensors_state.get("soil_pct"),
                        vpd_kpa=resp.get("vpd_kpa") or self.sensors_state.get("vpd_kpa"),
                        severity_pct=resp.get("severity_pct"),
                    )
            snap = dict(self.plant_state)
        self._push_hud()
        if self._ui is not None:
            try:
                self._ui.send_message("state", self.snapshot())
            except Exception:
                pass
        return {"ok": True, "plant": snap}

    def clear_plant_history(self) -> dict[str, Any]:
        resp = self._host_rpc({"op": "plant_clear"}, timeout=2.0)
        with self._lock:
            if resp and isinstance(resp.get("plant"), dict):
                self.plant_state.update(resp["plant"])
            else:
                self.plant_state["history"] = []
            return {"ok": True, "plant": dict(self.plant_state)}

    def sensors_snapshot(self) -> dict[str, Any]:
        with self._lock:
            snap = dict(self.sensors_state)
            ts = float(snap.get("ts", 0.0) or 0.0)
            if ts > 0.0:
                age = max(0.0, round(time.time() - ts, 1))
                snap["age_sec"] = age
                snap["online"] = age <= 8.0
            else:
                snap["age_sec"] = None
                snap["online"] = False
            if snap.get("vpd_kpa") is None and snap.get("temp_c") is not None and snap.get("hum") is not None:
                import math
                t_val = float(snap["temp_c"])
                rh_val = max(0.0, min(100.0, float(snap["hum"])))
                es = 0.6108 * math.exp((17.27 * t_val) / (t_val + 237.3))
                vpd = round(max(0.0, es * (1.0 - rh_val / 100.0)), 2)
                snap["vpd_kpa"] = vpd
                snap["vpd_state"] = "HIGH" if vpd > 1.6 else ("LOW" if vpd < 0.4 else "OPTIMAL")
            return snap

    def _ensure_llm(self) -> Any:
        with self._lock:
            if self.llm is not None:
                return self.llm
        if not HAS_LLM or LargeLanguageModel is None:
            return None
        client = LargeLanguageModel(
            system_prompt="UNO Q agri-rover. Reply in 1 short plain sentence (max 18 words) using only exact telemetry.",
            temperature=0.15,
            max_tokens=48,
            timeout=35,
        )
        with self._lock:
            self.llm = client
        return client

    def llm_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self.llm_state)

    def _build_telemetry_brief(self, snap: dict[str, Any]) -> str:
        cam = snap.get("camera") or {}
        bt = snap.get("bt") or {}
        nav = snap.get("nav") or {}
        depth = snap.get("depth") or {}
        vis = snap.get("vision") or {}
        sens = snap.get("sensors") or {}
        plant_snap = snap.get("plant") or {}
        dets = ", ".join(str(d.get("label", "")) for d in (vis.get("detections") or [])[:4]) or "none"
        return (
            f"Cam={cam.get('status')}({cam.get('fps')}fps) BT={bt.get('status')} cmd={bt.get('last_command')}. "
            f"Nav={nav.get('drive_mode')}/{nav.get('phase')} DepthReady={depth.get('ready')} "
            f"nearC={depth.get('near_center')} bestDir={depth.get('best_dir')}. "
            f"YOLO=[{dets}]. Plant={plant_snap.get('verdict')}({plant_snap.get('plant')}, Cond={plant_snap.get('condition', '--')}, Sev={plant_snap.get('severity_pct', 0)}% {plant_snap.get('severity_tier', 'NONE')}), "
            f"Causal={plant_snap.get('causal_code', 'STANDBY')}({plant_snap.get('causal_action', '')}). "
            f"ESP32_BLE={sens.get('online')}(src={sens.get('source')}, T={sens.get('temp_c')}C, "
            f"H={sens.get('hum')}%, VPD={sens.get('vpd_kpa')}kPa, Soil={sens.get('soil_pct')}% {sens.get('soil_state')})."
        )

    def _build_compact_llm_brief(self, snap: dict[str, Any]) -> str:
        cam = snap.get("camera") or {}
        bt = snap.get("bt") or {}
        nav = snap.get("nav") or {}
        sens = snap.get("sensors") or {}
        pl = snap.get("plant") or {}
        return (
            f"Cam={cam.get('status')},BT={bt.get('status')},Nav={nav.get('drive_mode')}/{nav.get('phase')},"
            f"Plant={pl.get('verdict')}({pl.get('plant')},{pl.get('condition','--')},Sev={pl.get('severity_pct',0)}%),"
            f"Causal={pl.get('causal_code','STANDBY')},Soil={sens.get('soil_pct')}%,T={sens.get('temp_c')}C,VPD={sens.get('vpd_kpa')}kPa"
        )

    def ask_rover_llm(self, question: str | None = None, lang: str | None = None) -> dict[str, Any]:
        with self._lock:
            eff_lang = str(lang or self.config.get("lang", "en") or "en").strip().lower()
        if eff_lang not in SUPPORTED_LANGS:
            eff_lang = "en"
        lang_name = SUPPORTED_LANGS[eff_lang]
        clean_q = str(question or "").strip() or (
            "Summarize rover camera, navigation, Bluetooth car, plant scan, and ESP32 BLE soil/climate status."
        )
        with self._llm_lock:
            snap = self.snapshot()
            brief = self._build_telemetry_brief(snap)
            compact_brief = self._build_compact_llm_brief(snap)
            pl_c = snap.get("plant") or {}
            sn_c = snap.get("sensors") or {}
            cache_key = (
                eff_lang,
                clean_q[:60],
                pl_c.get("verdict"),
                pl_c.get("causal_code"),
                sn_c.get("soil_dry"),
                (snap.get("nav") or {}).get("drive_mode"),
                bool(self.llm is not None),
            )
            cached = self._llm_cache.get(cache_key)
            if cached and (time.monotonic() - cached[0]) <= 8.0:
                out = dict(cached[1])
                out["latency_ms"] = 0.5
                with self._lock:
                    self.llm_state.update(out)
                return {"ok": True, "llm": out, "cached": True}

            with self._lock:
                self.llm_state.update({"status": "THINKING", "prompt": clean_q, "lang": eff_lang, "error": ""})
            if self._ui is not None:
                try:
                    self._ui.send_message("state", self.snapshot())
                except Exception:
                    pass

            lang_rule = (
                f"Respond in {lang_name} in 1 short sentence (max 15 words). "
                if eff_lang != "en"
                else "Reply in 1 short sentence. "
            )
            prompt = f"{lang_rule}Telemetry: {compact_brief}\nQ: {clean_q[:120]}"
            t0 = time.monotonic()
            reply = ""
            llm_model = ""
            llm_used = False
            err_msg = ""

            paused_depth = False
            with self._lock:
                if self.drive_mode == "manual" and self.config.get("depth_enabled", True):
                    paused_depth = True
            if paused_depth:
                self._host_rpc({"op": "set_depth", "enabled": False}, timeout=0.3)

            try:
                client = self._ensure_llm()
                if client is not None:
                    reply = str(client.chat(prompt)).strip()
                    llm_model = "arduino:llm (Qwen3.5-0.8B-Q4_0)"
                    llm_used = bool(reply)
            except Exception as exc:
                err_msg = f"arduino:llm: {str(exc)[:80]}"
            finally:
                if paused_depth:
                    self._host_rpc({"op": "set_depth", "enabled": True}, timeout=0.3)

            if not llm_used:
                host_llm = self._host_rpc(
                    {
                        "op": "llm_ask",
                        "prompt": prompt,
                        "system_prompt": (
                            "You are the UNO Q Rover onboard AI co-pilot. Answer briefly and factually "
                            "using only the provided live telemetry."
                        ),
                        "timeout": 35.0,
                    },
                    timeout=38.0,
                )
                if host_llm and host_llm.get("ok") and host_llm.get("reply"):
                    reply = str(host_llm["reply"]).strip()
                    llm_model = str(host_llm.get("model", "ollama"))
                    llm_used = True
                    err_msg = ""
                elif host_llm and host_llm.get("error") and not err_msg:
                    err_msg = str(host_llm.get("error"))

            dt_ms = round((time.monotonic() - t0) * 1000.0, 1)
            if not reply:
                cam_s = (snap.get("camera") or {}).get("status")
                bt_s = (snap.get("bt") or {}).get("status")
                nav_m = (snap.get("nav") or {}).get("drive_mode")
                pl_v = (snap.get("plant") or {}).get("verdict")
                sp_v = (snap.get("sensors") or {}).get("soil_pct")
                if eff_lang == "hi":
                    reply = f"[लाइव टेलीमेट्री सारांश] कैमरा: {cam_s}, ब्लूटूथ कार: {bt_s}, नेविगेशन: {nav_m}, पौधा: {pl_v}, मिट्टी की नमी: {sp_v}%।"
                elif eff_lang == "te":
                    reply = f"[లైవ్ టెలిమెట్రీ సారాంశం] కెమెరా: {cam_s}, బ్లూటూత్ కారు: {bt_s}, నావిగేషన్: {nav_m}, మొక్క: {pl_v}, నేల తేమ: {sp_v}%."
                elif eff_lang == "kn":
                    reply = f"[ಲೈವ್ ಟೆಲಿಮೆಟ್ರಿ ಸಾರಾಂಶ] ಕ್ಯಾಮೆರಾ: {cam_s}, ಬ್ಲೂಟೂತ್ ಕಾರು: {bt_s}, ನ್ಯಾವಿಗೇಶನ್: {nav_m}, ಸಸ್ಯ: {pl_v}, ಮಣ್ಣಿನ ತೇವಾಂಶ: {sp_v}%."
                else:
                    reply = f"[Live Telemetry Summary]\n{brief}"
                llm_model = "telemetry-fallback"

            now_txt = time.strftime("%H:%M:%S")
            pl_s = snap.get("plant") or {}
            sn_s = snap.get("sensors") or {}
            speech_en = (
                f"Rover { (snap.get('nav') or {}).get('drive_mode', 'manual') } mode. "
                f"Crop {pl_s.get('verdict', 'standby')}, {pl_s.get('causal_action', '')}. "
                f"Soil {sn_s.get('soil_pct', '--')} percent, VPD {sn_s.get('vpd_kpa', '--')} kPa."
            )
            with self._lock:
                self.llm_state.update({
                    "status": "READY" if llm_used else "READY_FALLBACK",
                    "llm_used": llm_used,
                    "llm_model": llm_model,
                    "reply": reply,
                    "speech_en": speech_en,
                    "latency_ms": dt_ms,
                    "updated_at": now_txt,
                    "error": err_msg,
                })
                out = dict(self.llm_state)
            self._llm_cache[cache_key] = (time.monotonic(), dict(out))
            if len(self._llm_cache) > 16:
                self._llm_cache.clear()
            if self._ui is not None:
                try:
                    self._ui.send_message("state", self.snapshot())
                except Exception:
                    pass
            return {"ok": True, "llm": out}

    def start_rover_llm(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        p = payload or {}
        q = p.get("question") or p.get("prompt")
        lang = p.get("lang")
        if p.get("async"):
            with self._lock:
                if self.llm_state.get("status") != "THINKING":
                    self.llm_state["status"] = "THINKING"
                    self.llm_state["lang"] = str(lang or self.config.get("lang", "en") or "en").strip().lower()
                    self.llm_state["error"] = ""
                    threading.Thread(
                        target=lambda: self.ask_rover_llm(q, lang=lang),
                        name="rover-web-llm",
                        daemon=True,
                    ).start()
            return {"ok": True, "llm": self.llm_snapshot()}
        return self.ask_rover_llm(q, lang=lang)

    def status_summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "camera": "RC UFO",
                "rtsp": self.config["rtsp_url"],
                "rotation": self.config["rotation"],
                "frames_received": self.frames_received,
                "stream_active": self.cam_status == "CONNECTED",
                "bt_status": self.bt_state.get("status", "DISCONNECTED"),
                "auto_mode": self.auto_mode,
                "sensors_online": bool(self.sensors_state.get("online", False)),
            }

    def snapshot(self) -> dict[str, Any]:
        sens = self.sensors_snapshot()
        with self._lock:
            return {
                "ok": True,
                "auto_mode": self.auto_mode,
                "mode": "AUTO" if self.auto_mode else "MANUAL",
                "config": dict(self.config),
                "camera": {
                    "status": self.cam_status,
                    "source": self.cam_source,
                    "error": self.cam_error,
                    "fps": round(self.cam_fps, 1),
                    "size": list(self.cam_size),
                    "frames_received": self.frames_received,
                },
                "bt": dict(self.bt_state),
                "joystick": dict(self.joystick),
                "vision": {
                    "yolo_enabled": self.config.get("yolo_enabled", True),
                    "target_class": self.config.get("target_class", "person"),
                    "detections": list(self.detections),
                    "yolo_ms": self.yolo_ms,
                    "yolo_runs": self.yolo_runs,
                },
                "nav": self._nav_snapshot(),
                "depth": dict(self.depth_state),
                "sensors": sens,
                "plant": dict(self.plant_state),
                "llm": dict(self.llm_state),
                "tft": {
                    "connected": self.mcu_connected,
                    "fps": self.tft_fps,
                    "flush_ms": self.tft_flush_ms,
                    "frames_sent": self.tft_frames_sent,
                    "bad_frames": self.tft_bad_frames,
                    "wire_bytes": self.wire_bytes_last,
                    "detail_mode": self.detail_mode,
                    "message": self.tft_message,
                    "d3_count": self.tft_d3_count,
                    "video_active": (self.drive_mode == "manual"),
                    "midas_active": (self.drive_mode == "autopilot"),
                },
                "host_connected": self.host_connected,
                "last_bridge_error": self.last_bridge_error,
                "low_bw_mode": bool(self.config.get("low_bw_mode", False)),
                "bw_saved_pct": 93 if self.config.get("low_bw_mode", False) else 0,
            }

    def export_farm_csv(self) -> str:
        import csv
        import io
        snap = self.snapshot()
        sens = snap.get("sensors") or {}
        mem = (snap.get("nav") or {}).get("memory") or {}
        pl = snap.get("plant") or {}
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["FREY PRECISION AGRICULTURE FIELD REPORT", time.strftime("%Y-%m-%d %H:%M:%S")])
        w.writerow(["Temp_C", "Humidity_Pct", "VPD_kPa", "Soil_Pct", "Water_Saved_Pct", "Visited_Cells"])
        w.writerow([
            sens.get("temp_c"), sens.get("hum"), sens.get("vpd_kpa"),
            sens.get("soil_pct"), mem.get("water_saved_pct"), mem.get("visited_count"),
        ])
        w.writerow([])
        w.writerow(["FIELD_HEATMAP_CELLS"])
        w.writerow(["X", "Y", "Status", "Soil_Pct", "VPD_kPa", "Severity_Pct", "Timestamp"])
        for hc in mem.get("health_cells") or []:
            w.writerow([hc.get("x"), hc.get("y"), hc.get("status"), hc.get("soil_pct"), hc.get("vpd_kpa"), hc.get("severity_pct"), hc.get("ts")])
        w.writerow([])
        w.writerow(["PLANT_SCAN_HISTORY"])
        w.writerow(["Time", "Crop", "Disease", "Verdict", "Confidence_Pct", "Source"])
        for h in pl.get("history") or []:
            w.writerow([h.get("time"), h.get("plant"), h.get("condition"), h.get("verdict"), h.get("confidence"), h.get("source")])
        return buf.getvalue()

    def on_ws_connect(self, sid: str) -> None:
        with self._lock:
            self._ws_clients.add(sid)
        if self._ui is not None:
            try:
                self._ui.send_message("state", self.snapshot(), room=sid)
            except Exception:
                pass

    def on_ws_disconnect(self, sid: str) -> None:
        with self._lock:
            self._ws_clients.discard(sid)


def create_app() -> tuple[UfoYoloCarService, WebUI]:
    ui = WebUI(assets_dir_path=str(ASSETS_DIR))
    svc = UfoYoloCarService(web_ui=ui)
    atexit.register(svc.stop)

    Bridge.provide("on_sw_click", svc.on_sw_click)
    Bridge.provide("on_mode_toggle", svc.on_mode_toggle)
    Bridge.provide("on_joy_edge", svc.on_joy_edge)
    Bridge.provide("on_d3_msg", svc.on_d3_msg)
    Bridge.provide("on_d3_ai", svc.on_d3_ai)

    def _mjpeg_response():
        from fastapi.responses import StreamingResponse

        def _gen():
            last_seq = -1
            with svc._lock:
                svc._stream_clients += 1
            try:
                while not svc._stop_event.is_set():
                    with svc._stream_cond:
                        if svc._stream_seq == last_seq and not svc._stop_event.is_set():
                            svc._stream_cond.wait_for(
                                lambda: svc._stream_seq != last_seq or svc._stop_event.is_set(),
                                timeout=0.5,
                            )
                        if svc._stop_event.is_set():
                            break
                        last_seq = svc._stream_seq
                        jpg = svc._latest_web_jpeg
                        low_bw = bool(svc.config.get("low_bw_mode", False))
                    if jpg and not svc._stop_event.is_set():
                        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                        if low_bw:
                            svc._stop_event.wait(0.95)
            except GeneratorExit:
                return
            finally:
                with svc._lock:
                    svc._stream_clients = max(0, svc._stream_clients - 1)

        return StreamingResponse(_gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    def _depth_mjpeg_response():
        from fastapi.responses import StreamingResponse

        def _gen_depth():
            last_mt = -1
            try:
                while not svc._stop_event.is_set():
                    jpg = None
                    try:
                        if HOST_DEPTH_PATH.exists():
                            mt = HOST_DEPTH_PATH.stat().st_mtime_ns
                            if mt != last_mt:
                                raw = HOST_DEPTH_PATH.read_bytes()
                                if raw.startswith(b"\xff\xd8"):
                                    last_mt = mt
                                    jpg = raw
                    except Exception:
                        pass
                    if jpg and not svc._stop_event.is_set():
                        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                    svc._stop_event.wait(0.25)
            except GeneratorExit:
                return

        return StreamingResponse(_gen_depth(), media_type="multipart/x-mixed-replace; boundary=frame")

    def _plant_snap_response():
        from fastapi.responses import Response

        if HOST_PLANT_PATH.exists():
            try:
                raw = HOST_PLANT_PATH.read_bytes()
                if raw.startswith(b"\xff\xd8"):
                    return Response(content=raw, media_type="image/jpeg")
            except Exception:
                pass
        return Response(content=make_placeholder_jpeg("PLANT AI READY", "53 Crop Classes + Foliage"), media_type="image/jpeg")

    def _wrap(fn):
        def _handler(payload: dict[str, Any] | None = None) -> dict[str, Any]:
            try:
                return fn(payload or {})
            except Exception as exc:
                return {"ok": False, "error": str(exc)}
        return _handler

    def _report_csv_response():
        from fastapi.responses import Response
        return Response(
            content=svc.export_farm_csv(),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": "attachment; filename=frey_farm_report.csv"},
        )

    ui.expose_api("GET", "/video", _mjpeg_response)
    ui.expose_api("GET", "/depth", _depth_mjpeg_response)
    ui.expose_api("GET", "/plant_snap", _plant_snap_response)
    ui.expose_api("GET", "/api/report.csv", _report_csv_response)
    ui.expose_api("GET", "/api/stream", _mjpeg_response)
    ui.expose_api("GET", "/status", lambda: svc.status_summary())
    ui.expose_api("GET", "/api/state", lambda: svc.snapshot())
    ui.expose_api("POST", "/api/config", _wrap(svc.update_config))
    ui.expose_api("POST", "/api/mode", _wrap(lambda p: svc.set_mode(bool(p.get("auto_mode", False)))))
    ui.expose_api("POST", "/api/nav/mode", _wrap(lambda p: svc.set_nav_mode(str(p.get("mode", "manual")))))
    ui.expose_api("POST", "/api/nav/route", _wrap(svc.set_route))
    ui.expose_api("POST", "/api/nav/pause", _wrap(lambda p: svc.pause_route(p.get("paused") if "paused" in p else None)))
    ui.expose_api("POST", "/api/nav/config", _wrap(svc.update_nav_config))
    ui.expose_api("POST", "/api/nav/goal", _wrap(svc.set_nav_goal))
    ui.expose_api("POST", "/api/nav/memory/clear", _wrap(lambda _p: svc.reset_nav_memory()))
    ui.expose_api("POST", "/api/nav/record", _wrap(lambda p: svc.set_recording(bool(p.get("recording", False)))))
    ui.expose_api("POST", "/api/tft/message", _wrap(svc.set_tft_message))
    ui.expose_api("POST", "/api/car/command", _wrap(lambda p: svc.manual_command(str(p.get("command", "stop")), float(p.get("hold_sec", 0.55)))))
    ui.expose_api("POST", "/api/bt/scan", _wrap(lambda _p: svc.bt_scan()))
    ui.expose_api("POST", "/api/bt/connect", _wrap(lambda p: svc.bt_connect(p.get("target", ""), p.get("pin", "1234"), int(p.get("channel", 1)))))
    ui.expose_api("POST", "/api/bt/disconnect", _wrap(lambda _p: svc.bt_disconnect()))
    ui.expose_api("POST", "/api/joy", _wrap(lambda p: svc.joy_action(str(p.get("action", "")))))
    ui.expose_api("GET", "/api/sensors", lambda: {"ok": True, "sensors": svc.sensors_snapshot()})
    ui.expose_api("POST", "/api/sensors", _wrap(svc.ingest_sensors))
    ui.expose_api("POST", "/api/sensors/config", _wrap(svc.update_config))
    ui.expose_api("GET", "/api/plant", lambda: {"ok": True, "plant": svc.plant_snapshot()})
    ui.expose_api("POST", "/api/plant/scan", _wrap(svc.scan_plant))
    ui.expose_api("POST", "/api/plant/config", _wrap(svc.update_config))
    ui.expose_api("POST", "/api/plant/clear", _wrap(lambda _p: svc.clear_plant_history()))
    ui.expose_api("GET", "/api/llm", lambda: {"ok": True, "llm": svc.llm_snapshot()})
    ui.expose_api("POST", "/api/llm/ask", _wrap(svc.start_rover_llm))

    ui.on_connect(svc.on_ws_connect)
    ui.on_disconnect(svc.on_ws_disconnect)
    ui.on_message("car_command", lambda _sid, d: svc.manual_command(str((d or {}).get("command", "stop"))))
    ui.on_message("set_mode", lambda _sid, d: svc.set_mode(bool((d or {}).get("auto_mode", False))))
    ui.on_message("update_config", lambda _sid, d: svc.update_config(d if isinstance(d, dict) else {}))
    return svc, ui


def main() -> None:
    logger.info("Starting UNO Q UFO YOLO & Bluetooth Car Controller...")
    svc, _ui = create_app()
    prev_term = signal.getsignal(signal.SIGTERM)

    def _on_term(signum: int, frame: Any) -> None:
        svc.stop()
        if callable(prev_term):
            prev_term(signum, frame)

    signal.signal(signal.SIGTERM, _on_term)
    threading.Thread(target=svc._ensure_llm, daemon=True).start()
    App.run()


if __name__ == "__main__":
    main()
