#!/usr/bin/env python3
"""
UNO Q Host Agent for RC UFO RTSP Camera + Bluetooth AFMotor Car.

Runs natively on the UNO Q Debian host so it can access:
  1. Direct host Wi-Fi / UDP FFmpeg RTSP camera stream (`rtsp://192.168.1.1:7070/webcam`)
  2. Native Linux Bluetooth SPP (`AF_BLUETOOTH` RFCOMM) for HC-05 / HC-06 + `/dev/tty*` 9600-baud serial
  3. IPC with App Lab container via `data/cam_frame.jpg`, `data/host_status.json`, & `data/host_cmd.sock`
"""

from __future__ import annotations

import json
import os
import pty
import re
import select
import signal
import socket
import struct
import subprocess
import termios
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None  # type: ignore[assignment]

APP_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = APP_DIR / "data"
MODELS_DIR = APP_DIR / "models"
CAM_FRAME_PATH = DATA_DIR / "cam_frame.jpg"
DEPTH_MAP_PATH = DATA_DIR / "depth_map.jpg"
MIDAS_ONNX_PATH = MODELS_DIR / "midas_v21_small_256.onnx"
FREY_PLANT_ONNX_PATH = MODELS_DIR / "frey_yolo11n_416.onnx"
AGRI_PLANT_ONNX_PATH = MODELS_DIR / "agrivision_yolo12n_416.onnx"
PLANT_CLASSES_PATH = MODELS_DIR / "plant_classes.json"
PLANT_SCAN_PATH = DATA_DIR / "plant_scan.jpg"
PLANT_UPLOAD_PATH = DATA_DIR / "plant_upload.jpg"
PLANT_HISTORY_PATH = DATA_DIR / "plant_history.json"
STATUS_PATH = DATA_DIR / "host_status.json"
CONFIG_PATH = DATA_DIR / "config.json"
SOCK_PATH = DATA_DIR / "host_cmd.sock"

DEFAULT_RTSP_URL = "rtsp://192.168.1.1:7070/webcam"
SENSOR_UDP_PORT = 7100
ESP32_BLE_COMPANY_ID = 0x4553

CMD_TO_BYTE: dict[str, bytes] = {
    "forward": b"F",
    "backward": b"B",
    "back": b"B",
    "left": b"L",
    "right": b"R",
    "stop": b"S",
    "f": b"F",
    "b": b"B",
    "l": b"L",
    "r": b"R",
    "s": b"S",
}

BT_MAC_RE = re.compile(r"^([0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}$")


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(payload)
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj: dict) -> None:
    raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    atomic_write_bytes(path, raw)


def map_car_command_byte(cmd: str) -> bytes:
    """Map directional drive command or raw single-char to AFMotor protocol byte (F/B/L/R/S)."""
    key = str(cmd or "").strip().lower()
    return CMD_TO_BYTE.get(key, b"S")


def parse_bluetoothctl_devices(output: str) -> list[dict]:
    """Parse `bluetoothctl devices` output into structured BT targets."""
    devices: list[dict] = []
    seen: set[str] = set()
    for line in str(output or "").splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) >= 2 and parts[0] == "Device" and BT_MAC_RE.match(parts[1]):
            mac = parts[1].upper()
            if mac in seen:
                continue
            seen.add(mac)
            name = parts[2].strip() if len(parts) > 2 else mac
            devices.append({"target": mac, "name": name[:36], "kind": "bluetooth"})
    return devices


def compute_midas_navigation_metrics(
    depth_map: np.ndarray,
    ema_floor_ref: float | None = None,
) -> tuple[dict, float]:
    """
    Convert raw MiDaS inverse-depth output (256x256, higher=closer) into scene-invariant
    5-sector obstacle clearance metrics calibrated for any indoor/outdoor environment.
    """
    arr = np.asarray(depth_map, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    h, w = arr.shape[:2]

    p5, p50, p95 = [float(v) for v in np.percentile(arr, [5.0, 50.0, 95.0])]
    floor_patch = arr[int(h * 0.76) : int(h * 0.95), int(w * 0.12) : int(w * 0.88)]
    floor_near = float(np.percentile(floor_patch, 75.0)) if floor_patch.size else p95
    upper_patch = arr[int(h * 0.10) : int(h * 0.30), int(w * 0.18) : int(w * 0.82)]
    upper_p50 = float(np.percentile(upper_patch, 50.0)) if upper_patch.size else p5

    cur_ref = max(p95, floor_near, 1.0)
    next_ema = cur_ref if ema_floor_ref is None else (0.88 * float(ema_floor_ref) + 0.12 * cur_ref)
    dyn_span = max(p95 - p5, 45.0)

    # 5 horizontal navigation sectors across forward obstacle horizon (y=22%..62%)
    y0, y1 = int(h * 0.22), int(h * 0.62)
    x_edges = [int(w * f) for f in (0.06, 0.23, 0.41, 0.59, 0.77, 0.94)]
    sectors: list[float] = []
    for i in range(5):
        patch = arr[y0:y1, x_edges[i] : x_edges[i + 1]]
        col_near = float(np.percentile(patch, 72.0)) if patch.size else p50
        rel_norm = max(0.0, min(1.0, (col_near - p5) / dyn_span))
        floor_norm = max(0.0, min(1.0, col_near / max(next_ema, 1.0)))
        closeness = round(max(0.0, min(1.0, 0.58 * rel_norm + 0.42 * floor_norm)), 3)
        sectors.append(closeness)

    near_left = round(0.55 * min(sectors[0], sectors[1]) + 0.45 * (sectors[0] + sectors[1]) * 0.5, 3)
    near_center = round(max(sectors[2], (sectors[1] + sectors[2] + sectors[3]) / 3.0), 3)
    near_right = round(0.55 * min(sectors[3], sectors[4]) + 0.45 * (sectors[3] + sectors[4]) * 0.5, 3)

    # Detect close blank wall occupying full height (top approaches floor depth uniformly)
    depth_gradient = floor_near / max(upper_p50, 1.0)
    wall_trap = bool(
        (depth_gradient < 1.15 and p50 >= 0.70 * next_ema)
        or (min(sectors) >= 0.78 and near_center >= 0.80)
    )
    if wall_trap:
        near_center = max(near_center, 0.92)

    clear_side = min(near_left, near_right)
    if wall_trap or (near_center >= 0.72 and near_left >= 0.68 and near_right >= 0.68):
        best_dir = "blocked"
    elif near_center >= 0.64:
        if clear_side + 0.05 < near_center:
            best_dir = "left" if near_left <= near_right else "right"
        else:
            best_dir = "blocked" if near_center >= 0.72 else "forward"
    elif clear_side + 0.14 < near_center:
        best_dir = "left" if near_left <= near_right else "right"
    else:
        best_dir = "forward"

    return {
        "sectors": sectors,
        "near_left": near_left,
        "near_center": near_center,
        "near_right": near_right,
        "wall_trap": wall_trap,
        "best_dir": best_dir,
    }, round(next_ema, 2)


def render_depth_heatmap_jpeg(depth_map: np.ndarray, metrics: dict) -> bytes | None:
    """Render compact 160x120 INFERNO heatmap with 5 clearance bars for WebUI."""
    if cv2 is None:
        return None
    arr = np.asarray(depth_map, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    lo, hi = float(np.percentile(arr, 3.0)), float(np.percentile(arr, 97.0))
    span = max(hi - lo, 20.0)
    u8 = np.clip((arr - lo) * (255.0 / span), 0, 255).astype(np.uint8)
    heat = cv2.applyColorMap(cv2.resize(u8, (160, 120), interpolation=cv2.INTER_LINEAR), cv2.COLORMAP_INFERNO)

    sectors = metrics.get("sectors", [0.0] * 5)
    bar_w = 28
    for i, val in enumerate(sectors[:5]):
        x0 = 10 + i * 28
        col = (34, 197, 94) if val < 0.55 else ((0, 175, 255) if val < 0.72 else (60, 60, 255))
        bh = max(3, int(round(val * 22)))
        cv2.rectangle(heat, (x0, 114 - bh), (x0 + bar_w - 4, 114), col, -1)
        cv2.rectangle(heat, (x0, 92), (x0 + bar_w - 4, 114), (210, 220, 235), 1)

    lbl = f"MIDAS {str(metrics.get('best_dir', 'fwd')).upper()} {int(round(metrics.get('near_center', 0)*100))}%"
    cv2.rectangle(heat, (0, 0), (160, 14), (10, 16, 28), -1)
    cv2.putText(heat, lbl, (5, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (235, 245, 255), 1, cv2.LINE_AA)
    ok, enc = cv2.imencode(".jpg", heat, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return enc.tobytes() if ok else None


def rotate_bgr_image(img: np.ndarray, deg: int) -> np.ndarray:
    """Rotate BGR frame to upright cockpit angle (consistent with PIL 270/90 convention)."""
    if cv2 is None:
        return img
    d = deg % 360
    if d == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if d == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if d == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def resolve_bt_target(target_or_name: str, devices: list[dict]) -> tuple[str, str]:
    """
    Resolve a MAC, /dev path, or friendly name (e.g. 'HC-05', 'Hc-05 1234')
    to (resolved_target, optional_extracted_pin).
    """
    raw = str(target_or_name or "").strip()
    if not raw:
        return "", ""
    if raw.startswith("/dev/") or BT_MAC_RE.match(raw):
        return raw.upper() if BT_MAC_RE.match(raw) else raw, ""

    # Support inputs like "Hc-05 1234" (name + pin) cleanly
    tokens = raw.split()
    pin_hint = tokens[-1] if (len(tokens) >= 2 and tokens[-1].isdigit() and len(tokens[-1]) in (4, 6)) else ""
    name_query = (" ".join(tokens[:-1]) if pin_hint else raw).lower()

    for d in devices:
        d_name = str(d.get("name", "")).lower()
        if d_name == raw.lower() or d_name == name_query or (name_query and name_query in d_name):
            return str(d.get("target", "")), pin_hint
    return raw, pin_hint


def list_serial_ports() -> list[dict]:
    """List USB / RFCOMM serial nodes on the UNO Q host."""
    ports: list[dict] = []
    dev_dir = Path("/dev")
    for pat in ("rfcomm*", "ttyUSB*", "ttyACM*"):
        for node in sorted(dev_dir.glob(pat)):
            ports.append({"target": str(node), "name": f"Serial {node.name}", "kind": "serial"})
    return ports


class BtCarLink:
    """Manages AFMotor.h 9600-baud link over Bluetooth SPP (RFCOMM) or Serial TTY."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._conn_lock = threading.Lock()
        self.target = ""
        self.pin = "1234"
        self.channel = 1
        self.status = "DISCONNECTED"
        self.error = ""
        self.last_cmd = "stop"
        self.last_byte = "S"
        self.latency_ms: float | None = None
        self.tx_count = 0
        self.scanned_devices: list[dict] = []

        self._rfcomm_sock: socket.socket | None = None
        self._tty_fd: int = -1
        self._last_cmd_ts = 0.0
        self._last_pulse_ts = 0.0
        self.auto_reconnect = False
        self.desired_target = ""
        self.desired_pin = "1234"
        self._connect_busy = False
        self._last_reconnect_try = 0.0

    def scan_devices(self, timeout_sec: float = 5.0) -> list[dict]:
        with self._lock:
            self.status = "SCANNING" if self.status == "DISCONNECTED" else self.status
        try:
            subprocess.run(
                ["bluetoothctl", "--timeout", str(max(2, int(timeout_sec))), "scan", "on"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout_sec + 3.0,
            )
        except Exception:
            pass
        bt_devs: list[dict] = []
        try:
            out = subprocess.check_output(
                ["bluetoothctl", "devices"], stderr=subprocess.DEVNULL, timeout=2.5
            ).decode("utf-8", "ignore")
            bt_devs = parse_bluetoothctl_devices(out)
        except Exception:
            pass
        combined = bt_devs + list_serial_ports()
        with self._lock:
            self.scanned_devices = combined
            if self.status == "SCANNING":
                self.status = "DISCONNECTED"
        return combined

    def _close_transport_locked(self) -> None:
        if self._rfcomm_sock is not None:
            try:
                self._rfcomm_sock.close()
            except OSError:
                pass
            self._rfcomm_sock = None
        if self._tty_fd >= 0:
            try:
                os.close(self._tty_fd)
            except OSError:
                pass
            self._tty_fd = -1

    def _pair_if_needed(self, mac: str, pin: str, force: bool = False) -> None:
        if not force:
            try:
                info = subprocess.check_output(
                    ["bluetoothctl", "info", mac], stderr=subprocess.DEVNULL, timeout=2.5
                ).decode("utf-8", "ignore")
                if "Paired: yes" in info:
                    if "Trusted: yes" not in info:
                        subprocess.run(
                            ["bluetoothctl", "trust", mac],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            timeout=2.0,
                        )
                    return
            except Exception:
                pass

        master, slave = pty.openpty()
        proc: subprocess.Popen | None = None
        try:
            proc = subprocess.Popen(
                ["bluetoothctl"],
                stdin=slave,
                stdout=slave,
                stderr=slave,
                close_fds=True,
            )
            os.close(slave)

            def _pty_cmd(cmd_str: str, wait_s: float) -> str:
                os.write(master, (cmd_str + "\n").encode("utf-8"))
                t0 = time.monotonic()
                acc = ""
                while (time.monotonic() - t0) < wait_s:
                    r, _, _ = select.select([master], [], [], 0.08)
                    if r:
                        chunk = os.read(master, 4096).decode("utf-8", "ignore")
                        acc += chunk
                        if "Enter PIN code:" in acc or "PIN code" in acc:
                            os.write(master, (pin + "\n").encode("utf-8"))
                            acc = ""
                        elif "Confirm passkey" in acc:
                            os.write(master, b"yes\n")
                            acc = ""
                        if "Pairing successful" in acc:
                            break
                return acc

            _pty_cmd("power on", 0.5)
            _pty_cmd("agent DisplayYesNo", 0.4)
            if force:
                _pty_cmd(f"remove {mac}", 0.8)
                _pty_cmd("scan on", 3.5)
                _pty_cmd("scan off", 0.4)
            _pty_cmd(f"trust {mac}", 0.5)
            _pty_cmd(f"pair {mac}", 8.0)
            try:
                os.write(master, b"quit\n")
            except OSError:
                pass
        except Exception:
            pass
        finally:
            if proc and proc.poll() is None:
                try:
                    proc.terminate()
                except Exception:
                    pass
            try:
                os.close(master)
            except OSError:
                pass

    def _refresh_devices_fast(self) -> list[dict]:
        bt_devs: list[dict] = []
        try:
            out = subprocess.check_output(
                ["bluetoothctl", "devices"], stderr=subprocess.DEVNULL, timeout=2.5
            ).decode("utf-8", "ignore")
            bt_devs = parse_bluetoothctl_devices(out)
        except Exception:
            pass
        combined = bt_devs + list_serial_ports()
        with self._lock:
            if combined:
                self.scanned_devices = combined
        return combined

    def connect(self, target: str, pin: str = "1234", channel: int = 1) -> bool:
        with self._conn_lock:
            return self._connect_locked(target, pin, channel)

    def _connect_locked(self, target: str, pin: str = "1234", channel: int = 1) -> bool:
        devs = self._refresh_devices_fast()
        tgt, pin_from_name = resolve_bt_target(target, devs)
        if tgt and not tgt.startswith("/dev/") and not BT_MAC_RE.match(tgt):
            devs = self.scan_devices(4.5)
            tgt, pin_from_name2 = resolve_bt_target(target, devs)
            pin_from_name = pin_from_name or pin_from_name2
        if not tgt:
            return False
        effective_pin = pin_from_name or pin or "1234"
        with self._lock:
            if (
                self.status == "CONNECTED"
                and self.target.upper() == tgt.upper()
                and (self._rfcomm_sock is not None or self._tty_fd >= 0)
            ):
                return True
            self.target = tgt
            self.pin = effective_pin
            self.channel = max(1, int(channel))
            self.desired_target = tgt
            self.desired_pin = effective_pin
            self.auto_reconnect = True
            self._connect_busy = True
            self.status = "CONNECTING"
            self.error = ""
            self._close_transport_locked()

        try:
            if tgt.startswith("/dev/"):
                try:
                    fd = os.open(tgt, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
                    attrs = termios.tcgetattr(fd)
                    attrs[0] = 0
                    attrs[1] = 0
                    attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
                    attrs[3] = 0
                    attrs[4] = termios.B9600
                    attrs[5] = termios.B9600
                    termios.tcsetattr(fd, termios.TCSANOW, attrs)
                    with self._lock:
                        self._tty_fd = fd
                        self.status = "CONNECTED"
                        self.error = ""
                    self.send_command("stop")
                    return True
                except Exception as exc:
                    with self._lock:
                        self.status = "DISCONNECTED"
                        self.error = str(exc)[:60]
                    return False

            if BT_MAC_RE.match(tgt):
                mac = tgt.upper()
                last_err = ""
                for attempt in range(3):
                    self._pair_if_needed(mac, effective_pin, force=(attempt == 2))
                    sock: socket.socket | None = None
                    try:
                        sock = socket.socket(socket.AF_BLUETOOTH, socket.SOCK_STREAM, socket.BTPROTO_RFCOMM)
                        sock.settimeout(6.5)
                        sock.connect((mac, self.channel))
                        sock.settimeout(0.8)
                        with self._lock:
                            self._rfcomm_sock = sock
                            self.status = "CONNECTED"
                            self.error = ""
                        self.send_command("stop")
                        return True
                    except Exception as exc:
                        last_err = str(exc)[:55]
                        if sock is not None:
                            try:
                                sock.close()
                            except OSError:
                                pass
                        if attempt < 2:
                            time.sleep(0.9 + attempt * 0.4)
                with self._lock:
                    self.status = "DISCONNECTED"
                    self.error = f"BT RFCOMM: {last_err}"
                return False

            with self._lock:
                self.status = "DISCONNECTED"
                self.error = "Invalid target (use BT MAC XX:XX:.. or /dev/ttyUSB0)"
            return False
        finally:
            with self._lock:
                self._connect_busy = False

    def disconnect(self) -> None:
        self.send_command("stop")
        with self._lock:
            self.auto_reconnect = False
            self._close_transport_locked()
            self.status = "DISCONNECTED"
            self.error = ""

    def send_command(self, cmd: str) -> bool:
        byte = map_car_command_byte(cmd)
        norm_cmd = {
            b"F": "forward",
            b"B": "backward",
            b"L": "left",
            b"R": "right",
            b"S": "stop",
        }.get(byte, "stop")

        with self._lock:
            self.last_cmd = norm_cmd
            self.last_byte = byte.decode("ascii")
            self._last_cmd_ts = time.monotonic()
            sock = self._rfcomm_sock
            fd = self._tty_fd
            if sock is None and fd < 0:
                return False

            t0 = time.monotonic()
            try:
                if sock is not None:
                    sock.sendall(byte)
                elif fd >= 0:
                    os.write(fd, byte)
                self.latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
                self.tx_count += 1
                self._last_pulse_ts = time.monotonic()
                return True
            except Exception as exc:
                self._close_transport_locked()
                self.status = "DISCONNECTED"
                self.error = str(exc)[:55]
                return False

    def auto_connect_hc05(self) -> None:
        cfg_path = APP_DIR / "data" / "config.json"
        cfg_tgt, cfg_pin = "HC-05", "1234"
        if cfg_path.exists():
            try:
                cfg = json.loads(cfg_path.read_text())
                if str(cfg.get("bt_target", "")).strip():
                    cfg_tgt = str(cfg["bt_target"]).strip()
                if str(cfg.get("bt_pin", "")).strip():
                    cfg_pin = str(cfg["bt_pin"]).strip()
            except Exception:
                pass
        devs = self._refresh_devices_fast()
        tgt, pin = resolve_bt_target(cfg_tgt, devs)
        if not BT_MAC_RE.match(tgt):
            devs = self.scan_devices(4.5)
            tgt, pin = resolve_bt_target(cfg_tgt, devs)
        if BT_MAC_RE.match(tgt) or tgt.startswith("/dev/"):
            self.connect(tgt, pin or cfg_pin or "1234", 1)

    def maybe_background_reconnect(self) -> None:
        now = time.monotonic()
        with self._lock:
            if (
                self._rfcomm_sock is not None
                or self._tty_fd >= 0
                or not self.auto_reconnect
                or not self.desired_target
                or self._connect_busy
                or (now - self._last_reconnect_try) < 6.0
            ):
                return
            self._last_reconnect_try = now
            tgt = self.desired_target
            pin = self.desired_pin or "1234"
            ch = self.channel
        threading.Thread(
            target=self.connect,
            args=(tgt, pin, ch),
            daemon=True,
        ).start()
    def tick_keepalive(self) -> None:
        with self._lock:
            if self._rfcomm_sock is None and self._tty_fd < 0:
                return
            now = time.monotonic()
            cmd = self.last_cmd
            age = now - self._last_cmd_ts
            since_pulse = now - self._last_pulse_ts

        if cmd != "stop" and age > 0.75:
            # Deadman fail-safe: stop car if Web/Joystick input stalls
            self.send_command("stop")
        elif cmd != "stop" and since_pulse >= 0.22:
            self.send_command(cmd)

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "status": self.status,
                "target": self.target,
                "last_command": self.last_cmd,
                "last_byte": self.last_byte,
                "latency_ms": self.latency_ms,
                "tx_count": self.tx_count,
                "error": self.error,
                "devices": list(self.scanned_devices) if self.scanned_devices else list_serial_ports(),
            }


class RtspFfmpegReceiver:
    """Captures MJPEG JPEG frames cleanly from RC UFO RTSP UDP via FFmpeg."""

    def __init__(self, rtsp_url: str = DEFAULT_RTSP_URL, fps: int = 20) -> None:
        self.rtsp_url = rtsp_url
        self.fps = max(5, min(30, int(fps)))
        self.frame_seq = 0
        self.cam_fps = 0.0
        self.status = "CONNECTING"
        self.error = ""
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._restart = threading.Event()
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._latest_jpg: bytes | None = None

    def set_url(self, url: str) -> None:
        clean = str(url or "").strip()
        if not clean:
            return
        with self._lock:
            if clean == self.rtsp_url:
                return
            self.rtsp_url = clean
            self.status = "RECONNECTING"
            self.error = ""
        self._restart.set()
        proc = self._proc
        if proc and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run_loop, name="rtsp-ffmpeg", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        proc = self._proc
        if proc and proc.poll() is None:
            try:
                proc.kill()
            except Exception:
                pass

    def _wake_ufo_rtsp(self, url: str) -> None:
        if "192.168.1.1" not in url:
            return
        try:
            u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            u.settimeout(0.3)
            u.sendto(b"\x06\x01", ("192.168.1.1", 7099))
            u.close()
            self._stop.wait(0.2)
        except OSError:
            pass

    def _run_loop(self) -> None:
        while not self._stop.is_set():
            self._restart.clear()
            with self._lock:
                url = self.rtsp_url
                self.status = "CONNECTING"
            self._wake_ufo_rtsp(url)

            cmd = [
                "ffmpeg",
                "-hide_banner",
                "-loglevel", "error",
                "-rtsp_transport", "udp",
                "-fflags", "nobuffer+discardcorrupt",
                "-flags", "low_delay",
                "-analyzeduration", "2500000",
                "-probesize", "500000",
                "-i", url,
                "-an",
                "-q:v", "3",
                "-f", "image2pipe",
                "-vcodec", "mjpeg",
                "pipe:1",
            ]
            proc: subprocess.Popen | None = None
            fps_t0 = time.monotonic()
            fps_cnt = 0
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    bufsize=0,
                )
                self._proc = proc
                buf = bytearray()
                last_rx_m = time.monotonic()
                while not self._stop.is_set() and not self._restart.is_set():
                    if proc.stdout is None:
                        break
                    rdy, _, _ = select.select([proc.stdout], [], [], 2.0)
                    now_m = time.monotonic()
                    if not rdy:
                        if (now_m - last_rx_m) >= 6.5:
                            with self._lock:
                                self.status = "RECONNECTING"
                                self.cam_fps = 0.0
                                self.error = "Camera stream stalled (>6.5s no frames)"
                            break
                        continue
                    chunk = os.read(proc.stdout.fileno(), 4096)
                    if not chunk:
                        break
                    buf.extend(chunk)
                    while True:
                        start = buf.find(b"\xff\xd8")
                        if start == -1:
                            if len(buf) > 2:
                                del buf[:-1]
                            break
                        end = buf.find(b"\xff\xd9", start + 2)
                        if end == -1:
                            if start > 0:
                                del buf[:start]
                            break
                        jpg = bytes(buf[start : end + 2])
                        del buf[: end + 2]

                        atomic_write_bytes(CAM_FRAME_PATH, jpg)
                        fps_cnt += 1
                        now = time.monotonic()
                        last_rx_m = now
                        with self._lock:
                            self._latest_jpg = jpg
                            self.frame_seq += 1
                            self.status = "CONNECTED"
                            self.error = ""
                            if (now - fps_t0) >= 1.0:
                                self.cam_fps = round(fps_cnt / (now - fps_t0), 1)
                                fps_cnt = 0
                                fps_t0 = now
                    if (time.monotonic() - last_rx_m) >= 7.0:
                        with self._lock:
                            self.status = "RECONNECTING"
                            self.cam_fps = 0.0
                            self.error = "Camera stalled (no JPEG frames)"
                        break
            except Exception as exc:
                with self._lock:
                    self.status = "DISCONNECTED"
                    self.error = str(exc)[:60]
            finally:
                if proc is not None:
                    try:
                        if proc.poll() is None:
                            proc.terminate()
                            try:
                                proc.wait(timeout=0.8)
                            except subprocess.TimeoutExpired:
                                proc.kill()
                                proc.wait(timeout=1.0)
                    except Exception:
                        pass
                    try:
                        if proc.stderr:
                            err_txt = proc.stderr.read().decode("utf-8", "ignore").strip()
                            if err_txt:
                                with self._lock:
                                    self.error = err_txt.splitlines()[-1][:70]
                    except Exception:
                        pass
                self._proc = None

            if not self._stop.is_set():
                with self._lock:
                    self.status = "DISCONNECTED"
                    self.cam_fps = 0.0
                self._stop.wait(2.0)

    def latest_frame(self) -> tuple[int, bytes | None]:
        with self._lock:
            return self.frame_seq, self._latest_jpg

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "rtsp_url": self.rtsp_url,
                "status": self.status,
                "error": self.error,
                "frame_seq": self.frame_seq,
                "cam_fps": self.cam_fps,
            }


class MidasDepthEstimator:
    """Async MiDaS v2.1 small depth engine on host OpenCV DNN (2 threads) leaving cores free."""

    _MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    _STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(self, cam: RtspFfmpegReceiver, rotation: int = 270, enabled: bool = True) -> None:
        self.cam = cam
        self.rotation = int(rotation) % 360
        self.enabled = bool(enabled)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._net = None
        self._ema_floor_ref: float | None = None
        self.state: dict = {
            "ready": False,
            "enabled": self.enabled,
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

    def configure(self, rotation: int | None = None, enabled: bool | None = None) -> None:
        with self._lock:
            if rotation is not None:
                self.rotation = int(rotation) % 360
                self._ema_floor_ref = None
            if enabled is not None:
                self.enabled = bool(enabled)
                self.state["enabled"] = self.enabled

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run_loop, name="midas-depth", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run_loop(self) -> None:
        last_seq = -1
        while not self._stop.is_set():
            with self._lock:
                en = self.enabled
                rot = self.rotation
            if not en or cv2 is None or not MIDAS_ONNX_PATH.exists():
                with self._lock:
                    self.state["ready"] = False
                    if not MIDAS_ONNX_PATH.exists():
                        self.state["error"] = "midas_v21_small_256.onnx missing"
                self._stop.wait(0.8)
                continue

            if self._net is None:
                try:
                    cv2.setNumThreads(2)
                    net = cv2.dnn.readNetFromONNX(str(MIDAS_ONNX_PATH))
                    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
                    self._net = net
                    with self._lock:
                        self.state["error"] = ""
                except Exception as exc:
                    with self._lock:
                        self.state["error"] = str(exc)[:60]
                    self._stop.wait(2.0)
                    continue

            seq, jpg = self.cam.latest_frame()
            if not jpg or seq == last_seq:
                self._stop.wait(0.05)
                continue
            last_seq = seq

            try:
                t0 = time.monotonic()
                bgr = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                if bgr is None:
                    continue
                bgr = rotate_bgr_image(bgr, rot)
                rgb = cv2.cvtColor(cv2.resize(bgr, (256, 256)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                inp = ((rgb - self._MEAN) / self._STD).transpose(2, 0, 1)[None, ...]
                self._net.setInput(inp)
                out = self._net.forward()
                ms = round((time.monotonic() - t0) * 1000.0, 1)

                metrics, next_ema = compute_midas_navigation_metrics(out, self._ema_floor_ref)
                self._ema_floor_ref = next_ema
                heat_jpg = render_depth_heatmap_jpeg(out, metrics)
                if heat_jpg:
                    atomic_write_bytes(DEPTH_MAP_PATH, heat_jpg)

                with self._lock:
                    self.state.update({
                        "ready": True,
                        "enabled": True,
                        "ms": ms,
                        "runs": int(self.state["runs"]) + 1,
                        "ts": round(time.time(), 2),
                        "error": "",
                        **metrics,
                    })
            except Exception as exc:
                with self._lock:
                    self.state["error"] = str(exc)[:60]
                self._stop.wait(0.4)

    def snapshot(self) -> dict:
        with self._lock:
            return dict(self.state)


def normalize_esp32_payload(
    payload: dict,
    dry_raw: int = 0,
    wet_raw: int = 0,
    alert_pct: int = 30,
    source: str = "wifi_udp",
) -> dict | None:
    """Normalize DHT11 + HW-103 telemetry dict from Wi-Fi, USB Serial, or BLE."""
    if not isinstance(payload, dict):
        return None
    if not any(k in payload for k in ("temp_c", "hum", "soil_pct", "soil_raw")):
        return None

    try:
        soil_raw = int(round(float(payload.get("soil_raw", 0))))
    except (TypeError, ValueError):
        soil_raw = 0
    soil_raw = max(0, min(4095, soil_raw))

    eff_dry = dry_raw if dry_raw > 0 else 3850
    eff_wet = wet_raw if wet_raw > 0 else 1400
    if (dry_raw > 0 or wet_raw > 0) and abs(eff_dry - eff_wet) >= 50 and soil_raw > 0:
        pct = int(round((eff_dry - soil_raw) * 100.0 / float(eff_dry - eff_wet)))
    else:
        try:
            pct = int(round(float(payload.get("soil_pct", 0))))
        except (TypeError, ValueError):
            pct = 0
    pct = max(0, min(100, pct))

    thresh = max(1, min(99, int(alert_pct)))
    soil_dry = bool(payload.get("soil_dry", False)) or (pct <= thresh)
    soil_state = "DRY" if pct <= thresh else ("WET" if pct >= 75 else "MOIST")

    def _fval(key: str) -> float | None:
        if payload.get(key) is None:
            return None
        try:
            v = float(payload[key])
            return None if np.isnan(v) else round(v, 1)
        except (TypeError, ValueError):
            return None

    dht_ok = bool(payload.get("dht_ok", payload.get("temp_c") is not None))
    temp_c = _fval("temp_c") if dht_ok else None
    hum = _fval("hum") if dht_ok else None
    heat_idx = _fval("heat_index_c") if dht_ok else None

    try:
        rssi = int(payload.get("rssi", 0))
    except (TypeError, ValueError):
        rssi = 0
    try:
        soil_do = int(payload.get("soil_do", -1))
    except (TypeError, ValueError):
        soil_do = -1

    return {
        "node": str(payload.get("node", "esp32-env-1"))[:32],
        "source": str(payload.get("source") or source)[:24],
        "temp_c": temp_c,
        "hum": hum,
        "heat_index_c": heat_idx,
        "dht_ok": dht_ok,
        "soil_raw": soil_raw,
        "soil_pct": pct,
        "soil_dry": soil_dry,
        "soil_state": soil_state,
        "soil_do": soil_do,
        "rssi": rssi,
        "ip": str(payload.get("ip", ""))[:40],
        "seq": int(payload.get("seq", 0) or 0),
        "btn_msg": int(payload.get("btn_msg", payload.get("btn_frey", 0)) or 0),
        "uptime_s": int(payload.get("uptime_s", 0) or 0),
    }


def decode_esp32_ble_mfg(company_id: int, raw_bytes: bytes | bytearray | list[int]) -> dict | None:
    """Decode compact 10-byte UNO Q ESP32 DHT11+HW-103 BLE ManufacturerData (Company ID 0x4553)."""
    if int(company_id) != ESP32_BLE_COMPANY_ID:
        return None
    buf = bytes(int(x) & 0xFF for x in raw_bytes)
    if len(buf) < 10 or buf[0] != 0xA1:
        return None
    flags = buf[1]
    dht_ok = bool(flags & 0x01)
    soil_dry = bool(flags & 0x02)
    btn_msg = (flags >> 2) & 0x07
    t10, h10 = struct.unpack_from("<hH", buf, 2)
    soil_pct = int(buf[6])
    soil_raw, = struct.unpack_from("<H", buf, 7)
    seq = int(buf[9])
    temp_c = round(t10 / 10.0, 1) if (dht_ok and t10 != -32768) else None
    hum = round(h10 / 10.0, 1) if (dht_ok and h10 != 0xFFFF) else None
    return {
        "src": "esp32_env",
        "node": "esp32-ble",
        "temp_c": temp_c,
        "hum": hum,
        "dht_ok": dht_ok and temp_c is not None,
        "soil_raw": soil_raw,
        "soil_pct": max(0, min(100, soil_pct)),
        "soil_dry": soil_dry,
        "btn_msg": btn_msg,
        "ip": "ble",
        "seq": seq,
    }


class Esp32SensorHub:
    """Receives live DHT11 + HW-103 soil telemetry from an ESP32 over UDP, USB Serial, HTTP poll, or BLE."""

    def __init__(
        self,
        esp_url: str = "",
        esp_serial: str = "auto",
        soil_dry_raw: int = 0,
        soil_wet_raw: int = 0,
        soil_alert_pct: int = 30,
        ble_sensors: bool = True,
        bt_busy_target_fn=None,
        bt_busy_scan_fn=None,
    ) -> None:
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._bt_busy_target_fn = bt_busy_target_fn
        self._bt_busy_scan_fn = bt_busy_scan_fn
        self.esp_url = str(esp_url or "").strip()
        self.esp_serial = str(esp_serial or "auto").strip()
        self.soil_dry_raw = max(0, min(4095, int(soil_dry_raw or 0)))
        self.soil_wet_raw = max(0, min(4095, int(soil_wet_raw or 0)))
        self.soil_alert_pct = max(1, min(99, int(soil_alert_pct or 30)))
        self.ble_sensors = bool(ble_sensors)

        self.packets = 0
        self.last_rx_ts = 0.0
        self.error = ""
        self.latest: dict = {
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
        }
        self._threads: list[threading.Thread] = []

    def configure(self, cfg: dict) -> None:
        with self._lock:
            if "esp_url" in cfg:
                self.esp_url = str(cfg.get("esp_url") or "").strip()
            if "esp_serial" in cfg:
                self.esp_serial = str(cfg.get("esp_serial") or "auto").strip()
            if "soil_dry_raw" in cfg:
                self.soil_dry_raw = max(0, min(4095, int(cfg.get("soil_dry_raw") or 0)))
            if "soil_wet_raw" in cfg:
                self.soil_wet_raw = max(0, min(4095, int(cfg.get("soil_wet_raw") or 0)))
            if "soil_alert_pct" in cfg:
                self.soil_alert_pct = max(1, min(99, int(cfg.get("soil_alert_pct") or 30)))
            if "ble_sensors" in cfg:
                self.ble_sensors = bool(cfg.get("ble_sensors"))

    def start(self) -> None:
        if any(t.is_alive() for t in self._threads):
            return
        self._threads = [
            threading.Thread(target=self._udp_loop, name="esp32-udp", daemon=True),
            threading.Thread(target=self._poll_loop, name="esp32-poll", daemon=True),
        ]
        for t in self._threads:
            t.start()

    def stop(self) -> None:
        self._stop.set()

    def ingest(self, payload: dict, source: str = "wifi_udp", remote_ip: str = "") -> dict | None:
        with self._lock:
            dry_r = self.soil_dry_raw
            wet_r = self.soil_wet_raw
            alert_p = self.soil_alert_pct
        norm = normalize_esp32_payload(payload, dry_raw=dry_r, wet_raw=wet_r, alert_pct=alert_p, source=source)
        if not norm:
            return None
        if remote_ip and not norm["ip"]:
            norm["ip"] = remote_ip
        with self._lock:
            self.latest = norm
            self.packets += 1
            self.last_rx_ts = time.time()
            self.error = ""
            if not self.esp_url and norm["ip"] and "." in norm["ip"] and norm["source"].startswith("wifi"):
                self.latest["discovered_url"] = f"http://{norm['ip']}/sensors"
        return norm

    def _udp_loop(self) -> None:
        srv = None
        try:
            srv = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("0.0.0.0", SENSOR_UDP_PORT))
            srv.settimeout(0.8)
        except Exception as exc:
            with self._lock:
                self.error = f"UDP {SENSOR_UDP_PORT}: {exc}"
            return

        try:
            while not self._stop.is_set():
                try:
                    data, addr = srv.recvfrom(2048)
                except socket.timeout:
                    continue
                except OSError:
                    break
                txt = data.decode("utf-8", "ignore").strip()
                if not txt.startswith("{"):
                    continue
                try:
                    obj = json.loads(txt)
                    self.ingest(obj, source="wifi_udp", remote_ip=addr[0])
                except Exception:
                    continue
        finally:
            try:
                srv.close()
            except OSError:
                pass

    def _poll_http(self, target_url: str) -> bool:
        u = target_url.strip()
        if not u:
            return False
        if not u.startswith(("http://", "https://")):
            u = f"http://{u}"
        if not u.endswith("/sensors") and u.count("/") <= 2:
            u = u.rstrip("/") + "/sensors"
        try:
            req = urllib.request.Request(u, headers={"Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=1.2) as resp:
                obj = json.loads(resp.read(4096).decode("utf-8", "ignore"))
            return self.ingest(obj, source="wifi_http") is not None
        except Exception as exc:
            with self._lock:
                self.error = f"ESP HTTP: {str(exc)[:60]}"
            return False

    def _poll_serial_once(self, port_cfg: str) -> bool:
        try:
            import serial  # type: ignore
        except ImportError:
            return False

        busy = self._bt_busy_target_fn() if callable(self._bt_busy_target_fn) else ""
        candidates: list[str] = []
        if port_cfg and port_cfg != "auto":
            candidates = [port_cfg]
        else:
            for pat in ("ttyUSB*", "ttyACM*"):
                candidates.extend(str(p) for p in sorted(Path("/dev").glob(pat)))
        candidates = [p for p in candidates if p and p != busy]
        if not candidates:
            return False

        for dev in candidates:
            if self._stop.is_set():
                break
            try:
                with serial.Serial(dev, 115200, timeout=0.6) as ser:
                    deadline = time.monotonic() + 2.2
                    while time.monotonic() < deadline and not self._stop.is_set():
                        raw = ser.readline()
                        if not raw:
                            continue
                        line = raw.decode("utf-8", "ignore").strip()
                        if line.startswith("{") and "soil" in line:
                            obj = json.loads(line)
                            if self.ingest(obj, source="usb_serial", remote_ip=dev):
                                return True
            except Exception:
                continue
        return False

    def _poll_ble_once(self) -> bool:
        if callable(self._bt_busy_scan_fn) and self._bt_busy_scan_fn():
            return False
        try:
            import dbus  # type: ignore
        except ImportError:
            return False
        adapter = None
        try:
            bus = dbus.SystemBus()
            adapter = dbus.Interface(bus.get_object("org.bluez", "/org/bluez/hci0"), "org.bluez.Adapter1")
            om = dbus.Interface(bus.get_object("org.bluez", "/"), "org.freedesktop.DBus.ObjectManager")
            try:
                adapter.SetDiscoveryFilter({"Transport": "le", "DuplicateData": True})
                adapter.StartDiscovery()
            except Exception:
                pass
            self._stop.wait(1.6)
            objs = om.GetManagedObjects()
            matched = False
            for _path, ifaces in objs.items():
                dev = ifaces.get("org.bluez.Device1")
                if not dev:
                    continue
                mfg = dev.get("ManufacturerData") or {}
                for cid, raw in mfg.items():
                    decoded = decode_esp32_ble_mfg(int(cid), raw)
                    if decoded:
                        decoded["rssi"] = int(dev.get("RSSI", 0) or 0)
                        if self.ingest(decoded, source="ble_beacon"):
                            matched = True
            return matched
        except Exception as exc:
            with self._lock:
                self.error = f"ESP BLE: {str(exc)[:60]}"
            return False
        finally:
            if adapter is not None:
                try:
                    adapter.StopDiscovery()
                except Exception:
                    pass
                try:
                    # Reset filter so Classic Bluetooth scans still discover HC-05
                    adapter.SetDiscoveryFilter({})
                except Exception:
                    pass

    def _poll_loop(self) -> None:
        ble_next_ts = 0.0
        while not self._stop.wait(1.5):
            with self._lock:
                u = self.esp_url
                s_cfg = self.esp_serial
                ble_on = self.ble_sensors
                src = str(self.latest.get("source", ""))
                age = time.time() - self.last_rx_ts if self.last_rx_ts > 0 else 999.0

            if u:
                self._poll_http(u)
            if age > 3.5 and s_cfg and s_cfg.lower() != "off":
                self._poll_serial_once(s_cfg)

            now_m = time.monotonic()
            need_ble = ble_on and (src == "ble_beacon" or age > 3.5)
            if need_ble and now_m >= ble_next_ts:
                got_ble = self._poll_ble_once()
                ble_next_ts = time.monotonic() + (1.2 if got_ble or src == "ble_beacon" else 4.0)

    def snapshot(self) -> dict:
        with self._lock:
            now = time.time()
            age = round(now - self.last_rx_ts, 1) if self.last_rx_ts > 0 else None
            online = bool(self.last_rx_ts > 0 and (now - self.last_rx_ts) <= 8.0)
            snap = dict(self.latest)
            snap.update({
                "online": online,
                "age_sec": age,
                "packets": self.packets,
                "ts": round(self.last_rx_ts, 2) if self.last_rx_ts > 0 else 0.0,
                "esp_url": self.esp_url,
                "esp_serial": self.esp_serial,
                "ble_sensors": self.ble_sensors,
                "soil_dry_raw": self.soil_dry_raw,
                "soil_wet_raw": self.soil_wet_raw,
                "soil_alert_pct": self.soil_alert_pct,
                "error": self.error,
            })
            return snap


def ask_host_ollama(
    prompt: str,
    system_prompt: str = "",
    model: str = "",
    timeout_sec: float = 35.0,
) -> dict:
    """Query local UNO Q host Ollama daemon (`127.0.0.1:11434`) as LLM fallback."""
    base = "http://127.0.0.1:11434"
    chosen = model.strip()
    try:
        if not chosen:
            with urllib.request.urlopen(urllib.request.Request(f"{base}/api/tags"), timeout=1.2) as r:
                tags = json.loads(r.read(65536).decode("utf-8", "ignore"))
            models = [m.get("name", "") for m in (tags.get("models") or []) if m.get("name")]
            if not models:
                return {"ok": False, "error": "No Ollama models installed"}
            chosen = models[0]
        body = json.dumps({
            "model": chosen,
            "stream": False,
            "options": {"temperature": 0.2, "num_predict": 240},
            "messages": [
                *(
                    [{"role": "system", "content": system_prompt}]
                    if system_prompt
                    else []
                ),
                {"role": "user", "content": prompt},
            ],
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_sec) as r:
            res = json.loads(r.read(131072).decode("utf-8", "ignore"))
        reply = str(((res.get("message") or {}).get("content")) or "").strip()
        if not reply:
            return {"ok": False, "error": "Empty Ollama reply", "model": chosen}
        return {"ok": True, "reply": reply, "model": f"ollama:{chosen}"}
    except Exception as exc:
        return {"ok": False, "error": f"Ollama unavailable: {str(exc)[:80]}"}


def letterbox_bgr_416(img: np.ndarray, size: int = 416) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize and pad BGR image preserving aspect ratio for 416x416 YOLO plant models."""
    h, w = img.shape[:2]
    r = min(float(size) / max(1, h), float(size) / max(1, w))
    nw, nh = int(round(w * r)), int(round(h * r))
    dw, dh = (size - nw) / 2.0, (size - nh) / 2.0
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR) if (w, h) != (nw, nh) else img
    top, bot = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bot, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return padded, r, (dw, dh)


def parse_yolo_plant_output(
    output: np.ndarray,
    classes_list: list[dict],
    ratio: float,
    pad: tuple[float, float],
    orig_shape: tuple[int, int],
    conf_thresh: float = 0.25,
    nms_thresh: float = 0.45,
    pack_name: str = "frey",
) -> list[dict]:
    """Decode Ultralytics YOLO11/YOLO12 ONNX output `[1, 4+C, N]` into enriched GOOD/BAD plant detections."""
    mat = np.asarray(output, dtype=np.float32)
    if mat.ndim == 3:
        expected_c = len(classes_list) + 4
        if mat.shape[1] == expected_c and mat.shape[2] != expected_c:
            mat = mat[0].T
        else:
            mat = mat[0].T if mat.shape[1] < mat.shape[2] else mat[0]
    if mat.ndim != 2 or mat.shape[1] <= 4 or not classes_list:
        return []

    cls_scores = mat[:, 4:]
    max_scores = cls_scores.max(axis=1)
    keep_mask = max_scores >= float(conf_thresh)
    if not np.any(keep_mask):
        return []

    filt = mat[keep_mask]
    scores = max_scores[keep_mask]
    cids = cls_scores[keep_mask].argmax(axis=1)
    if len(filt) > 100:
        top_k = np.argsort(scores)[::-1][:100]
        filt = filt[top_k]
        scores = scores[top_k]
        cids = cids[top_k]

    orig_h, orig_w = orig_shape
    pad_w, pad_h = pad
    boxes: list[list[int]] = []
    confs: list[float] = []
    ids: list[int] = []
    inv_r = 1.0 / max(ratio, 1e-6)

    for i in range(len(filt)):
        cx, cy, bw, bh = filt[i, :4]
        x1 = int(max(0, round(((cx - bw * 0.5) - pad_w) * inv_r)))
        y1 = int(max(0, round(((cy - bh * 0.5) - pad_h) * inv_r)))
        x2 = int(min(orig_w, round(((cx + bw * 0.5) - pad_w) * inv_r)))
        y2 = int(min(orig_h, round(((cy + bh * 0.5) - pad_h) * inv_r)))
        boxes.append([x1, y1, max(1, x2 - x1), max(1, y2 - y1)])
        confs.append(float(scores[i]))
        ids.append(int(cids[i]))

    if cv2 is not None:
        idxs = cv2.dnn.NMSBoxes(boxes, confs, float(conf_thresh), float(nms_thresh))
        flat = list(np.asarray(idxs).reshape(-1)) if len(idxs) > 0 else []
    else:
        flat = sorted(range(len(confs)), key=lambda j: confs[j], reverse=True)[:5]

    out: list[dict] = []
    for idx in flat:
        cid = ids[idx]
        if cid < 0 or cid >= len(classes_list):
            continue
        meta = classes_list[cid]
        x, y, w, h = boxes[idx]
        healthy = bool(meta.get("is_healthy", False))
        out.append({
            "pack": pack_name,
            "class_id": cid,
            "crop": str(meta.get("crop", "Crop")),
            "disease": str(meta.get("disease", "Unknown")),
            "is_healthy": healthy,
            "verdict": "GOOD" if healthy else "BAD",
            "display_name": str(meta.get("display_name", meta.get("raw_name", "Crop"))),
            "confidence": round(confs[idx], 3),
            "pct": int(round(confs[idx] * 100.0)),
            "recommendation": str(meta.get("recommendation", "")),
            "bbox": [x, y, x + w, y + h],
        })
    out.sort(key=lambda d: d["confidence"], reverse=True)
    return out


def assess_leaf_foliage_health(bgr: np.ndarray) -> dict:
    """Fallback visual foliage check (green vs chlorosis/necrosis) for houseplants outside the 11 crop classes."""
    arr = np.asarray(bgr, dtype=np.uint8)
    if arr.ndim != 3 or arr.size == 0 or cv2 is None:
        return {"is_plant": False, "verdict": "NO_PLANT", "green_pct": 0.0, "stress_pct": 0.0}
    small = cv2.resize(arr, (96, 96), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    leaf_pixels = (s >= 38) & (v >= 35)
    healthy_green = leaf_pixels & (h >= 34) & (h <= 88)
    yellow_stress = leaf_pixels & (h >= 16) & (h < 34)
    brown_rot = (s >= 30) & (v >= 25) & (v < 155) & (h >= 5) & (h < 16)

    total = float(arr.shape[0] and (96 * 96))
    green_r = float(np.count_nonzero(healthy_green)) / total
    stress_r = float(np.count_nonzero(yellow_stress | brown_rot)) / total
    foliage_total = green_r + stress_r

    if foliage_total < 0.14 or green_r < 0.04:
        return {
            "is_plant": False,
            "verdict": "NO_PLANT",
            "green_pct": round(green_r * 100.0, 1),
            "stress_pct": round(stress_r * 100.0, 1),
        }
    stress_share = stress_r / max(foliage_total, 1e-6)
    is_bad = stress_share >= 0.34
    conf_pct = int(round(min(92.0, 52.0 + abs(0.34 - stress_share) * 90.0)))
    return {
        "is_plant": True,
        "verdict": "BAD" if is_bad else "GOOD",
        "confidence": round(conf_pct / 100.0, 3),
        "pct": conf_pct,
        "green_pct": round(green_r * 100.0, 1),
        "stress_pct": round(stress_r * 100.0, 1),
    }


def build_plant_verdict(
    detections: list[dict],
    foliage: dict,
    sensors: dict | None = None,
    scan_ms: float = 0.0,
    source: str = "live_cam",
) -> dict:
    """Synthesize final Which Plant + GOOD/BAD health verdict fused with ESP32 soil/DHT11 telemetry."""
    sens = sensors or {}
    soil_note = ""
    if sens.get("online"):
        sp = sens.get("soil_pct")
        tc = sens.get("temp_c")
        if sens.get("soil_dry"):
            soil_note = f" | Soil ALERT: DRY ({sp}%, T={tc}C) — water plant!"
        else:
            soil_note = f" | Soil MOIST ({sp}%, T={tc}C)"

    if detections and foliage.get("is_plant", True):
        top = detections[0]
        bad_dets = [d for d in detections if not d.get("is_healthy")]
        good_dets = [d for d in detections if d.get("is_healthy")]
        # Prefer reporting BAD if a clear disease lesion (>=0.28) co-occurs with healthy leaves
        primary = bad_dets[0] if (bad_dets and bad_dets[0]["confidence"] >= max(0.28, top["confidence"] - 0.12)) else top
        verdict = primary["verdict"]
        rec = primary.get("recommendation") or (
            "Foliage looks healthy." if verdict == "GOOD" else "Isolate affected leaves and inspect undersides."
        )
        return {
            "ok": True,
            "has_plant": True,
            "plant": primary["crop"],
            "condition": primary["disease"],
            "display_name": primary["display_name"],
            "verdict": verdict,
            "confidence": primary["pct"],
            "model_pack": primary.get("pack", "onnx"),
            "detections": detections[:8],
            "healthy_count": len(good_dets),
            "diseased_count": len(bad_dets),
            "foliage_green_pct": foliage.get("green_pct", 0.0),
            "foliage_stress_pct": foliage.get("stress_pct", 0.0),
            "recommendation": rec + soil_note,
            "scan_ms": round(scan_ms, 1),
            "source": source,
            "ts": round(time.time(), 2),
        }

    if foliage.get("is_plant"):
        verdict = str(foliage.get("verdict", "GOOD"))
        cond = "Chlorosis / Leaf Spot Stress" if verdict == "BAD" else "Healthy Green Foliage"
        rec = (
            "Yellow/brown leaf stress detected; inspect soil moisture, pests, and drainage."
            if verdict == "BAD"
            else "Green foliage outside the 11 crop packs looks visually healthy."
        )
        return {
            "ok": True,
            "has_plant": True,
            "plant": "General Plant / Leaf",
            "condition": cond,
            "display_name": f"General Plant — {cond}",
            "verdict": verdict,
            "confidence": int(foliage.get("pct", 60)),
            "model_pack": "foliage_hsv",
            "detections": [],
            "healthy_count": 1 if verdict == "GOOD" else 0,
            "diseased_count": 1 if verdict == "BAD" else 0,
            "foliage_green_pct": foliage.get("green_pct", 0.0),
            "foliage_stress_pct": foliage.get("stress_pct", 0.0),
            "recommendation": rec + soil_note,
            "scan_ms": round(scan_ms, 1),
            "source": source,
            "ts": round(time.time(), 2),
        }

    return {
        "ok": True,
        "has_plant": False,
        "plant": "None",
        "condition": "No leaf or crop detected",
        "display_name": "No plant in frame",
        "verdict": "NO_PLANT",
        "confidence": 0,
        "model_pack": "none",
        "detections": [],
        "healthy_count": 0,
        "diseased_count": 0,
        "foliage_green_pct": foliage.get("green_pct", 0.0),
        "foliage_stress_pct": foliage.get("stress_pct", 0.0),
        "recommendation": "Point the camera closely at a leaf/plant or upload a leaf photo." + soil_note,
        "scan_ms": round(scan_ms, 1),
        "source": source,
        "ts": round(time.time(), 2),
    }


class PlantClassifier:
    """Runs FREY (30-class) + AgriVision (23-class) ONNX plant disease classifiers via OpenCV DNN."""

    def __init__(self, cam: RtspFfmpegReceiver, sensors: Esp32SensorHub, rotation: int = 270) -> None:
        self.cam = cam
        self.sensors = sensors
        self.rotation = rotation
        self.pack = "all"
        self.conf = 0.25
        self.watch = False
        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._nets: dict[str, Any] = {}
        self._classes: dict[str, list[dict]] = {"frey": [], "agrivision": []}
        self._load_classes()
        self.history: list[dict] = self._load_history()
        self.state: dict = {
            "ready": FREY_PLANT_ONNX_PATH.exists() or AGRI_PLANT_ONNX_PATH.exists(),
            "watch": False,
            "pack": self.pack,
            "conf": self.conf,
            "num_classes": len(self._classes["frey"]) + len(self._classes["agrivision"]),
            "has_plant": False,
            "plant": "Ready",
            "condition": "Press Scan Plant or upload leaf photo",
            "display_name": "Plant Classifier Standby (11 crops / 53 classes)",
            "verdict": "WAIT",
            "confidence": 0,
            "recommendation": "Supports Banana, Cauliflower, Chilli, Groundnut, Radish, Corn, Cotton, Jute, Rice, Sugarcane, Wheat + general foliage.",
            "detections": [],
            "scan_ms": None,
            "scans": 0,
            "error": "",
            "history": list(self.history),
        }

    def _load_classes(self) -> None:
        try:
            if PLANT_CLASSES_PATH.exists():
                raw = json.loads(PLANT_CLASSES_PATH.read_text(encoding="utf-8"))
                self._classes["frey"] = list(raw.get("frey") or [])
                self._classes["agrivision"] = list(raw.get("agrivision") or [])
        except Exception:
            pass

    def _load_history(self) -> list[dict]:
        try:
            if PLANT_HISTORY_PATH.exists():
                data = json.loads(PLANT_HISTORY_PATH.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    return data[-20:]
        except Exception:
            pass
        return []

    def configure(self, rotation: int | None = None, watch: bool | None = None, pack: str | None = None, conf: float | None = None) -> None:
        with self._lock:
            if rotation is not None:
                self.rotation = int(rotation) % 360
            if watch is not None:
                self.watch = bool(watch)
                self.state["watch"] = self.watch
            if pack in ("all", "frey", "agrivision"):
                self.pack = str(pack)
                self.state["pack"] = self.pack
            if conf is not None:
                self.conf = max(0.1, min(0.95, float(conf)))
                self.state["conf"] = round(self.conf, 2)

    def _ensure_net(self, key: str):
        if key in self._nets:
            return self._nets[key]
        if cv2 is None:
            return None
        path = FREY_PLANT_ONNX_PATH if key == "frey" else AGRI_PLANT_ONNX_PATH
        if not path.exists():
            return None
        cv2.setNumThreads(2)
        net = cv2.dnn.readNetFromONNX(str(path))
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self._nets[key] = net
        return net

    def classify_bgr(self, bgr: np.ndarray, source: str = "live_cam", record: bool = True) -> dict:
        if cv2 is None or bgr is None or bgr.size == 0:
            return {"ok": False, "error": "Invalid image or OpenCV unavailable"}

        with self._lock:
            pack = self.pack
            conf = self.conf

        t0 = time.monotonic()
        foliage = assess_leaf_foliage_health(bgr)
        detections: list[dict] = []

        # Fast 2ms foliage pre-gate on live camera avoids wasting ~1.3s CPU on blank/dark non-plant rooms
        run_onnx = bool(foliage.get("is_plant")) or (source == "upload")
        if run_onnx:
            packs = ("frey", "agrivision") if pack == "all" else (pack,)
            with self._infer_lock:
                padded, ratio, pad = letterbox_bgr_416(bgr, 416)
                blob = cv2.dnn.blobFromImage(padded, 1.0 / 255.0, (416, 416), swapRB=True, crop=False)
                for p_key in packs:
                    net = self._ensure_net(p_key)
                    cls_list = self._classes.get(p_key, [])
                    if net is None or not cls_list:
                        continue
                    net.setInput(blob)
                    out = net.forward()
                    detections.extend(
                        parse_yolo_plant_output(
                            out, cls_list, ratio, pad, bgr.shape[:2],
                            conf_thresh=conf, nms_thresh=0.45, pack_name=p_key,
                        )
                    )
            detections.sort(key=lambda d: d["confidence"], reverse=True)

        dt_ms = (time.monotonic() - t0) * 1000.0
        res = build_plant_verdict(detections, foliage, sensors=self.sensors.snapshot(), scan_ms=dt_ms, source=source)

        # Render crisp annotated image with GREEN (GOOD) / RED (BAD) boxes and top badge
        vis_img = bgr.copy()
        for det in res["detections"]:
            x1, y1, x2, y2 = det["bbox"]
            col = (34, 197, 94) if det["verdict"] == "GOOD" else (48, 68, 239)
            cv2.rectangle(vis_img, (x1, y1), (x2, y2), col, 2)
            tag = f"{det['verdict']}: {det['crop']} {det['pct']}%"
            cv2.rectangle(vis_img, (x1, max(0, y1 - 18)), (min(vis_img.shape[1], x1 + len(tag) * 7 + 8), y1), col, -1)
            cv2.putText(vis_img, tag, (x1 + 3, max(12, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        hdr_col = (22, 140, 62) if res["verdict"] == "GOOD" else ((36, 48, 200) if res["verdict"] == "BAD" else (40, 50, 70))
        cv2.rectangle(vis_img, (0, 0), (vis_img.shape[1], 24), hdr_col, -1)
        hdr_txt = f"{res['verdict']}: {res['display_name']} ({res['confidence']}%)"[:48]
        cv2.putText(vis_img, hdr_txt, (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
        ok_enc, enc = cv2.imencode(".jpg", vis_img, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
        if ok_enc:
            atomic_write_bytes(PLANT_SCAN_PATH, enc.tobytes())

        with self._lock:
            scans = int(self.state.get("scans", 0)) + 1
            if record and (res["has_plant"] or source == "upload"):
                entry = {
                    "ts": round(time.time(), 2),
                    "time": time.strftime("%H:%M:%S"),
                    "plant": res["plant"],
                    "condition": res["condition"],
                    "verdict": res["verdict"],
                    "confidence": res["confidence"],
                    "source": source,
                }
                self.history = (self.history + [entry])[-20:]
                try:
                    atomic_write_json(PLANT_HISTORY_PATH, self.history)
                except Exception:
                    pass
            res["scans"] = scans
            res["ready"] = True
            res["watch"] = self.watch
            res["pack"] = self.pack
            res["conf"] = self.conf
            res["num_classes"] = len(self._classes["frey"]) + len(self._classes["agrivision"])
            res["error"] = ""
            res["history"] = list(self.history)
            self.state = res
            return dict(self.state)

    def scan_live_or_upload(self, upload_name: str = "") -> dict:
        if cv2 is None:
            return {"ok": False, "error": "OpenCV unavailable"}
        if upload_name:
            up_path = (DATA_DIR / Path(upload_name).name)
            if not up_path.exists():
                return {"ok": False, "error": "Uploaded image not found"}
            bgr = cv2.imread(str(up_path))
            if bgr is None:
                return {"ok": False, "error": "Could not decode uploaded image"}
            return self.classify_bgr(bgr, source="upload", record=True)

        _seq, jpg = self.cam.latest_frame()
        if not jpg:
            return {"ok": False, "error": "Camera frame unavailable — upload a leaf photo or connect RC UFO Wi-Fi"}
        bgr = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            return {"ok": False, "error": "Could not decode camera JPEG"}
        with self._lock:
            rot = self.rotation
        bgr = rotate_bgr_image(bgr, rot)
        return self.classify_bgr(bgr, source="live_cam", record=True)

    def clear_history(self) -> dict:
        with self._lock:
            self.history = []
            self.state["history"] = []
            try:
                if PLANT_HISTORY_PATH.exists():
                    PLANT_HISTORY_PATH.unlink()
            except OSError:
                pass
            return dict(self.state)

    def start(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._watch_loop, name="plant-watch", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _watch_loop(self) -> None:
        while not self._stop.wait(2.8):
            with self._lock:
                w = self.watch
            if not w:
                continue
            _seq, jpg = self.cam.latest_frame()
            if not jpg or cv2 is None:
                continue
            bgr = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is not None:
                with self._lock:
                    rot = self.rotation
                self.classify_bgr(rotate_bgr_image(bgr, rot), source="live_watch", record=False)

    def snapshot(self) -> dict:
        with self._lock:
            return dict(self.state)


class CarHostAgent:
    """Runs RTSP receiver + BT SPP link + UNIX command socket for container bridge."""

    def __init__(self) -> None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        rtsp_url = DEFAULT_RTSP_URL
        bt_target = ""
        rotation = 270
        depth_enabled = True
        esp_cfg: dict = {}
        try:
            if CONFIG_PATH.exists():
                cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
                rtsp_url = str(cfg.get("rtsp_url", DEFAULT_RTSP_URL))
                bt_target = str(cfg.get("bt_target", ""))
                rotation = int(cfg.get("rotation", 270))
                depth_enabled = bool(cfg.get("depth_enabled", True))
                esp_cfg = cfg
        except Exception:
            pass

        self.cam = RtspFfmpegReceiver(rtsp_url=rtsp_url)
        self.depth = MidasDepthEstimator(self.cam, rotation=rotation, enabled=depth_enabled)
        self.bt = BtCarLink()
        self.sensors = Esp32SensorHub(
            esp_url=str(esp_cfg.get("esp_url", "")),
            esp_serial=str(esp_cfg.get("esp_serial", "auto")),
            soil_dry_raw=int(esp_cfg.get("soil_dry_raw", 0) or 0),
            soil_wet_raw=int(esp_cfg.get("soil_wet_raw", 0) or 0),
            soil_alert_pct=int(esp_cfg.get("soil_alert_pct", 30) or 30),
            ble_sensors=bool(esp_cfg.get("ble_sensors", True)),
            bt_busy_target_fn=lambda: self.bt.target,
            bt_busy_scan_fn=lambda: bool(self.bt.status == "SCANNING" or self.bt._connect_busy),
        )
        self.plant = PlantClassifier(self.cam, self.sensors, rotation=rotation)
        self.plant.configure(
            watch=bool(esp_cfg.get("plant_watch", False)),
            pack=str(esp_cfg.get("plant_pack", "all")),
            conf=float(esp_cfg.get("plant_conf", 0.25) or 0.25),
        )
        if bt_target:
            threading.Thread(target=self.bt.connect, args=(bt_target, "1234"), daemon=True).start()
        else:
            threading.Thread(target=self.bt.auto_connect_hc05, daemon=True).start()
        self.stop_event = threading.Event()
        self._status_lock = threading.Lock()
        self._sock: socket.socket | None = None

    def _start_socket_server(self) -> None:
        if SOCK_PATH.exists():
            try:
                SOCK_PATH.unlink()
            except OSError:
                pass
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(SOCK_PATH))
        os.chmod(SOCK_PATH, 0o666)
        srv.listen(16)
        srv.settimeout(0.25)
        self._sock = srv

        def _handle_conn(conn: socket.socket) -> None:
            with conn:
                try:
                    conn.settimeout(2.0)
                    chunks = []
                    while True:
                        part = conn.recv(8192)
                        if not part:
                            break
                        chunks.append(part)
                        if b"\n" in part or sum(len(c) for c in chunks) > 65536:
                            break
                    raw = b"".join(chunks)
                    res: dict = {"ok": True}
                    for line in raw.decode("utf-8", "ignore").splitlines():
                        line = line.strip()
                        if line:
                            res = self._handle_cmd(json.loads(line))
                    conn.sendall((json.dumps(res) + "\n").encode("utf-8"))
                except Exception:
                    pass

        def _accept_loop() -> None:
            while not self.stop_event.is_set():
                try:
                    conn, _ = srv.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                threading.Thread(target=_handle_conn, args=(conn,), daemon=True).start()

        threading.Thread(target=_accept_loop, daemon=True).start()

    def _write_status_now(self) -> None:
        with self._status_lock:
            status_doc = {
                "ts": round(time.time(), 2),
                "camera": self.cam.snapshot(),
                "bt": self.bt.snapshot(),
                "depth": self.depth.snapshot(),
                "sensors": self.sensors.snapshot(),
                "plant": self.plant.snapshot(),
            }
            atomic_write_json(STATUS_PATH, status_doc)

    def _handle_cmd(self, msg: dict) -> dict:
        op = msg.get("op", "")
        if op == "car_cmd":
            ok = self.bt.send_command(str(msg.get("cmd", "stop")))
            self._write_status_now()
            return {"ok": ok, "bt": self.bt.snapshot()}
        if op == "set_rtsp":
            self.cam.set_url(str(msg.get("url", DEFAULT_RTSP_URL)))
            self._write_status_now()
            return {"ok": True}
        if op == "set_depth":
            rot = int(msg["rotation"]) if "rotation" in msg else None
            self.depth.configure(
                rotation=rot,
                enabled=bool(msg["enabled"]) if "enabled" in msg else None,
            )
            if rot is not None:
                self.plant.configure(rotation=rot)
            self._write_status_now()
            return {"ok": True, "depth": self.depth.snapshot()}
        if op == "plant_scan":
            res = self.plant.scan_live_or_upload(str(msg.get("upload_path", "")))
            self._write_status_now()
            return res
        if op == "set_plant":
            self.plant.configure(
                rotation=int(msg["rotation"]) if "rotation" in msg else None,
                watch=bool(msg["watch"]) if "watch" in msg else None,
                pack=str(msg["pack"]) if "pack" in msg else None,
                conf=float(msg["conf"]) if "conf" in msg else None,
            )
            self._write_status_now()
            return {"ok": True, "plant": self.plant.snapshot()}
        if op == "plant_clear":
            res = self.plant.clear_history()
            self._write_status_now()
            return {"ok": True, "plant": res}
        if op == "set_sensors":
            self.sensors.configure(msg)
            self._write_status_now()
            return {"ok": True, "sensors": self.sensors.snapshot()}
        if op == "sensor_ingest":
            norm = self.sensors.ingest(
                msg.get("data") or {},
                source=str(msg.get("source", "wifi_http")),
                remote_ip=str(msg.get("remote_ip", "")),
            )
            self._write_status_now()
            return {"ok": norm is not None, "sensors": self.sensors.snapshot()}
        if op == "bt_scan":
            devs = self.bt.scan_devices(float(msg.get("timeout", 4.0)))
            self._write_status_now()
            return {"ok": True, "devices": devs}
        if op == "bt_connect":
            ok = self.bt.connect(
                str(msg.get("target", "")),
                str(msg.get("pin", "1234")),
                int(msg.get("channel", 1)),
            )
            self._write_status_now()
            return {"ok": ok, "bt": self.bt.snapshot()}
        if op == "bt_disconnect":
            self.bt.disconnect()
            self._write_status_now()
            return {"ok": True, "bt": self.bt.snapshot()}
        if op == "llm_ask":
            return ask_host_ollama(
                prompt=str(msg.get("prompt", "")),
                system_prompt=str(msg.get("system_prompt", "")),
                model=str(msg.get("model", "")),
                timeout_sec=float(msg.get("timeout", 35.0) or 35.0),
            )
        return {"ok": False, "error": f"Unknown op: {op}"}

    def run(self) -> None:
        self.cam.start()
        self.depth.start()
        self.sensors.start()
        self.plant.start()
        self._start_socket_server()
        threading.Thread(target=self.bt.auto_connect_hc05, daemon=True).start()

        signal.signal(signal.SIGTERM, lambda *_: self.stop_event.set())
        signal.signal(signal.SIGINT, lambda *_: self.stop_event.set())

        try:
            while not self.stop_event.is_set():
                if not SOCK_PATH.exists():
                    self._start_socket_server()
                self.bt.tick_keepalive()
                self.bt.maybe_background_reconnect()
                self._write_status_now()
                self.stop_event.wait(0.04)
        finally:
            self.bt.disconnect()
            self.plant.stop()
            self.sensors.stop()
            self.depth.stop()
            self.cam.stop()
            if self._sock:
                try:
                    self._sock.close()
                except OSError:
                    pass
            if SOCK_PATH.exists():
                try:
                    SOCK_PATH.unlink()
                except OSError:
                    pass


if __name__ == "__main__":
    CarHostAgent().run()
