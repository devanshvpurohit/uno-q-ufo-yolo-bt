import os
import sys
import time
import unittest
import zlib
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "host_agent"))

import main as app_main  # noqa: E402
import car_host_agent as host_agent  # noqa: E402


class TestUfoYoloCar(unittest.TestCase):
    def test_palette_rotate_and_bayer_quantize(self) -> None:
        self.assertEqual(len(app_main.PAL_BYTES), 512)
        self.assertEqual(app_main.BAYER_120.shape, (120, 120))

        landscape = Image.new("RGB", (640, 480), (40, 120, 220))
        rot90 = app_main.rotate_pil_image(landscape, 90)
        self.assertEqual(rot90.size, (480, 640))
        rot270 = app_main.rotate_pil_image(landscape, 270)
        self.assertEqual(rot270.size, (480, 640))
        rot180 = app_main.rotate_pil_image(landscape, 180)
        self.assertEqual(rot180.size, (640, 480))

        self.assertEqual(app_main.DEFAULT_CONFIG["rotation"], 270)
        self.assertEqual(app_main.DEFAULT_CONFIG["tft_align_deg"], 0)
        self.assertEqual(app_main.DEFAULT_CONFIG["confidence"], 0.28)
        self.assertEqual(app_main.DEFAULT_CONFIG["bt_target"], "HC-05")

        idx_fit, rgb_fit = app_main.quantize_smooth_tft_indices(rot90, fit_mode="fit", use_dither=True)
        self.assertEqual(len(idx_fit), 120 * 120)
        self.assertEqual(rgb_fit.shape, (120, 120, 3))

        noisy = Image.new("RGB", (480, 640), (43, 118, 223))
        idx_stable, arr_stable = app_main.quantize_smooth_tft_indices(
            noisy, fit_mode="fit", use_dither=True, prev_rgb_arr=rgb_fit
        )
        self.assertEqual(idx_stable, idx_fit)

        gradual = Image.new("RGB", (480, 640), (56, 120, 220))
        _idx_ema, arr_ema = app_main.quantize_smooth_tft_indices(
            gradual, fit_mode="fit", use_dither=True, prev_rgb_arr=arr_stable
        )
        # Gradual diff=16 should smoothly EMA blend between 40 and 56 (~52)
        self.assertTrue(49 <= int(arr_ema[60, 60, 0]) <= 54)

        idx_pad, _ = app_main.quantize_smooth_tft_indices(rot90, fit_mode="contain", use_dither=False)
        self.assertEqual(len(idx_pad), 120 * 120)
        idx_tilt, arr_tilt = app_main.quantize_smooth_tft_indices(rot90, fit_mode="fit", use_dither=True, align_deg=-48)
        self.assertEqual(len(idx_tilt), 120 * 120)
        self.assertEqual(arr_tilt.shape, (120, 120, 3))

    def test_encode_tft_frame_120x120_tiers(self) -> None:
        n_frame = app_main.TFT_W * app_main.TFT_H
        displayed = bytearray(n_frame)
        solid = bytes([25] * n_frame)

        comp, flags, mode = app_main.encode_tft_frame(solid, displayed, force_keyframe=True, interlace_field=0)
        self.assertEqual(flags, 0)
        self.assertEqual(mode, "120x120 HD")
        self.assertLessEqual(len(comp), app_main.COMP_BUF_MAX)

        comp2, _f2, mode2 = app_main.encode_tft_frame(solid, displayed, force_keyframe=False, interlace_field=1)
        self.assertEqual(comp2, b"")
        self.assertEqual(mode2, "IDLE")

        edited = bytearray(solid)
        for i in range(100, 180):
            edited[i] = 140
        comp3, flags3, mode3 = app_main.encode_tft_frame(bytes(edited), displayed, force_keyframe=False, interlace_field=0)
        self.assertEqual(flags3, app_main.MODE_XOR)
        self.assertEqual(mode3, "120x120 XOR")
        xor_decoded = zlib.decompressobj(wbits=-10).decompress(comp3)
        self.assertEqual(len(xor_decoded), n_frame)

        rng = os.urandom(n_frame)
        comp4, flags4, mode4 = app_main.encode_tft_frame(rng, displayed, force_keyframe=True, interlace_field=1)
        self.assertIn(mode4, ("60x120 TURBO", "60x60 SCAN", "DROP"))
        if mode4 != "DROP":
            self.assertLessEqual(len(comp4), app_main.COMP_BUF_MAX)
            self.assertTrue(flags4 & app_main.MODE_LOW_HALF)

    def test_steering_yolo_and_joystick(self) -> None:
        self.assertEqual(app_main.joystick_to_car_cmd(0.0, 0.8), "forward")
        self.assertEqual(app_main.joystick_to_car_cmd(0.0, -0.8), "backward")
        self.assertEqual(app_main.joystick_to_car_cmd(-0.8, 0.1), "left")
        self.assertEqual(app_main.joystick_to_car_cmd(0.8, 0.1), "right")
        self.assertEqual(app_main.joystick_to_car_cmd(0.1, 0.1), "stop")

        dets = [
            {"label": "chair", "confidence": 0.9, "bbox": [10, 10, 50, 80]},
            {"label": "person", "confidence": 0.75, "bbox": [180, 20, 260, 200]},
        ]
        cmd, tgt = app_main.decide_yolo_follow_cmd(dets, img_w=480, target_class="person")
        self.assertEqual(cmd, "forward")
        self.assertIsNotNone(tgt)

        cmd_l, _ = app_main.decide_yolo_follow_cmd(
            [{"label": "person", "confidence": 0.8, "bbox": [10, 10, 80, 120]}],
            img_w=480,
            target_class="person",
        )
        self.assertEqual(cmd_l, "left")

        cmd_r, _ = app_main.decide_yolo_follow_cmd(
            [{"label": "person", "confidence": 0.8, "bbox": [380, 10, 470, 120]}],
            img_w=480,
            target_class="person",
        )
        self.assertEqual(cmd_r, "right")

        boxed = app_main.draw_yolo_boxes(Image.new("RGB", (480, 640), (0, 0, 0)), dets, tgt)
        self.assertEqual(boxed.size, (480, 640))

    def test_service_controls_and_config(self) -> None:
        svc = app_main.UfoYoloCarService(web_ui=None, start_threads=False)
        self.addCleanup(svc.stop)

        res_cfg = svc.update_config({"rotation": 270, "tft_align_deg": -48, "fit_mode": "contain", "confidence": 0.28})
        self.assertTrue(res_cfg["ok"])
        self.assertEqual(res_cfg["config"]["rotation"], 270)
        self.assertEqual(res_cfg["config"]["tft_align_deg"], -48)
        self.assertEqual(res_cfg["config"]["fit_mode"], "contain")

        nx0, ny0 = app_main.normalize_stick(2048, 3900, 2048, 2048, flags=0)
        self.assertGreater(ny0, 0.5)

        svc.on_mode_toggle(1)
        self.assertTrue(svc.snapshot()["auto_mode"])
        svc.on_sw_click(2048, 2048)
        self.assertFalse(svc.snapshot()["auto_mode"])

        st = svc.status_summary()
        self.assertEqual(st["camera"], "RC UFO")
        self.assertEqual(st["rotation"], 270)

    def test_autopilot_nav_and_route_sequencer(self) -> None:
        # 1. Unstick recovery takes priority
        c_u1, ph_u1, _ = app_main.decide_autopilot_step([], 320, 240, unstick_rem=0.8)
        self.assertEqual((c_u1, ph_u1), ("backward", "UNSTICK BACK"))
        c_u2, ph_u2, _ = app_main.decide_autopilot_step([], 320, 240, unstick_rem=0.3)
        self.assertEqual((c_u2, ph_u2), ("right", "UNSTICK TURN"))

        # 2. Target arrival hold vs tracking vs obstacle avoid
        c_hold, ph_hold, _ = app_main.decide_autopilot_step(
            [{"label": "person", "confidence": 0.85, "bbox": [20, 10, 280, 220]}], 320, 240, "person"
        )
        self.assertEqual((c_hold, ph_hold), ("stop", "TARGET HOLD"))

        c_avoid, ph_avoid, _ = app_main.decide_autopilot_step(
            [{"label": "chair", "confidence": 0.72, "bbox": [30, 20, 230, 210]}], 320, 240, "person"
        )
        self.assertEqual((c_avoid, ph_avoid), ("right", "AVOID OBS"))

        c_lock, ph_lock, _ = app_main.decide_autopilot_step(
            [{"label": "person", "confidence": 0.90, "bbox": [120, 40, 200, 180]}], 320, 240, "person"
        )
        self.assertEqual((c_lock, ph_lock), ("forward", "LOCK FWD"))

        # 3. Search sweep cycle when target lost
        self.assertEqual(app_main.decide_autopilot_step([], 320, 240, search_elapsed=0.4)[:2], ("forward", "SCAN FWD"))
        self.assertEqual(app_main.decide_autopilot_step([], 320, 240, search_elapsed=1.3)[:2], ("left", "SCAN LEFT"))
        self.assertEqual(app_main.decide_autopilot_step([], 320, 240, search_elapsed=1.8)[:2], ("stop", "SCAN YOLO"))

        # 4. Route sanitization & service mode API
        clean = app_main.sanitize_route_steps([
            {"cmd": "forward", "dur": 25.0},
            {"cmd": "bogus", "dur": 1.0},
            {"cmd": "left", "dur": 0.5},
        ])
        self.assertEqual(clean, [{"cmd": "forward", "dur": 15.0}, {"cmd": "left", "dur": 0.5}])

        svc = app_main.UfoYoloCarService(web_ui=None, start_threads=False)
        self.addCleanup(svc.stop)
        self.assertEqual(svc.set_nav_mode("autopilot")["drive_mode"], "autopilot")
        res_r = svc.set_route({"preset": "scan360", "start": True, "loop": True, "avoid": True})
        self.assertEqual(res_r["nav"]["drive_mode"], "route")
        self.assertEqual(len(res_r["nav"]["route_steps"]), 12)
        svc.set_recording(True)
        self.assertTrue(svc.snapshot()["nav"]["route_recording"])
        svc.set_recording(False)
        self.assertFalse(svc.snapshot()["nav"]["route_recording"])
        svc.on_sw_click(2048, 2048)
        self.assertEqual(svc.snapshot()["nav"]["drive_mode"], "manual")

        # 5. MiDaS depth fusion + committed escape hysteresis
        d_wall = {"ready": True, "near_center": 0.90, "near_left": 0.85, "near_right": 0.40, "wall_trap": True, "best_dir": "blocked"}
        self.assertEqual(app_main.decide_autopilot_step([], 320, 240, depth_info=d_wall)[:2], ("backward", "MIDAS WALL B"))

        d_esc = {"ready": True, "near_center": 0.62, "near_left": 0.30, "near_right": 0.78, "wall_trap": False, "best_dir": "left"}
        self.assertEqual(
            app_main.decide_autopilot_step([], 320, 240, depth_info=d_esc, escape_dir="left", escape_rem=0.5)[:2],
            ("left", "MIDAS ESC L"),
        )

        d_roam = {"ready": True, "near_center": 0.35, "near_left": 0.40, "near_right": 0.42, "wall_trap": False, "best_dir": "forward"}
        self.assertEqual(app_main.decide_autopilot_step([], 320, 240, search_elapsed=1.0, depth_info=d_roam)[:2], ("forward", "MIDAS FWD"))


class TestCarHostAgent(unittest.TestCase):
    def test_afmotor_command_mapping(self) -> None:
        self.assertEqual(host_agent.map_car_command_byte("forward"), b"F")
        self.assertEqual(host_agent.map_car_command_byte("backward"), b"B")
        self.assertEqual(host_agent.map_car_command_byte("left"), b"L")
        self.assertEqual(host_agent.map_car_command_byte("right"), b"R")
        self.assertEqual(host_agent.map_car_command_byte("stop"), b"S")
        self.assertEqual(host_agent.map_car_command_byte("unknown"), b"S")

    def test_bluetoothctl_device_parser(self) -> None:
        raw = (
            "Device 98:D3:31:F5:12:34 HC-05\n"
            "Device 70:8C:F2:02:88:1B devansh MacBook\n"
            "Device invalid lines\n"
        )
        devs = host_agent.parse_bluetoothctl_devices(raw)
        self.assertEqual(len(devs), 2)
        self.assertEqual(devs[0]["target"], "98:D3:31:F5:12:34")
        self.assertEqual(devs[0]["name"], "HC-05")

    def test_resolve_bt_target_hc05_and_pin(self) -> None:
        devs = [
            {"target": "70:8C:F2:02:88:1B", "name": "devansh MacBook"},
            {"target": "20:25:08:00:CC:A7", "name": "HC-05"},
        ]
        self.assertEqual(host_agent.resolve_bt_target("HC-05", devs), ("20:25:08:00:CC:A7", ""))
        self.assertEqual(host_agent.resolve_bt_target("Hc-05 1234", devs), ("20:25:08:00:CC:A7", "1234"))
        self.assertEqual(host_agent.resolve_bt_target("20:25:08:00:CC:A7", devs), ("20:25:08:00:CC:A7", ""))

    def test_midas_navigation_metrics_all_rooms(self) -> None:
        # Open hallway / room: far top (120), closer floor (650), clear center & obstacle right
        hall = np.linspace(120.0, 650.0, 256, dtype=np.float32)[:, None] * np.ones((1, 256), dtype=np.float32)
        hall[56:165, 110:250] = 610.0  # obstacle center/right, open left corridor
        m_hall, ema = host_agent.compute_midas_navigation_metrics(hall, ema_floor_ref=None)
        self.assertFalse(m_hall["wall_trap"])
        self.assertEqual(m_hall["best_dir"], "left")
        self.assertLess(m_hall["near_left"], m_hall["near_right"])

        # Clear forward open room
        open_rm = np.linspace(100.0, 680.0, 256, dtype=np.float32)[:, None] * np.ones((1, 256), dtype=np.float32)
        m_open, _ = host_agent.compute_midas_navigation_metrics(open_rm, ema_floor_ref=ema)
        self.assertFalse(m_open["wall_trap"])
        self.assertEqual(m_open["best_dir"], "forward")

        # Close blank wall directly in front of lens (flat uniform high depth top-to-bottom)
        wall = np.full((256, 256), 630.0, dtype=np.float32)
        m_wall, _ = host_agent.compute_midas_navigation_metrics(wall, ema_floor_ref=ema)
        self.assertTrue(m_wall["wall_trap"])
        self.assertEqual(m_wall["best_dir"], "blocked")

    def test_esp32_dht11_hw103_ingest_and_ble_decode(self) -> None:
        # 1. Host normalizer + live ADC calibration
        norm = host_agent.normalize_esp32_payload(
            {"temp_c": 27.6, "hum": 58.2, "soil_raw": 2400, "soil_pct": 50},
            dry_raw=3600,
            wet_raw=1200,
            alert_pct=30,
            source="wifi_udp",
        )
        self.assertIsNotNone(norm)
        self.assertEqual(norm["soil_pct"], 50)
        self.assertEqual(norm["soil_state"], "MOIST")
        self.assertFalse(norm["soil_dry"])

        # Dry soil alert trigger via calibrated threshold
        dry_norm = host_agent.normalize_esp32_payload(
            {"temp_c": 31.0, "hum": 40.0, "soil_raw": 3400, "soil_pct": 18},
            dry_raw=3600,
            wet_raw=1200,
            alert_pct=30,
        )
        self.assertTrue(dry_norm["soil_dry"])
        self.assertEqual(dry_norm["soil_state"], "DRY")

        # 2. BLE compact 10-byte payload decoding (after Company ID 0x4553 stripped by BlueZ)
        import struct
        ble_bytes = bytes([0xA1, 0x01]) + struct.pack("<hHBHB", 284, 615, 68, 1980, 7)
        dec = host_agent.decode_esp32_ble_mfg(0x4553, ble_bytes)
        self.assertIsNotNone(dec)
        self.assertEqual(dec["temp_c"], 28.4)
        self.assertEqual(dec["hum"], 61.5)
        self.assertEqual(dec["soil_pct"], 68)
        self.assertEqual(dec["soil_raw"], 1980)

        # 3. Service /api/sensors ingestion & calibration override
        svc = app_main.UfoYoloCarService(web_ui=None, start_threads=False)
        self.addCleanup(svc.stop)
        svc.update_config({"soil_dry_raw": 3800, "soil_wet_raw": 1400, "soil_alert_pct": 30})
        res = svc.ingest_sensors({"temp_c": 26.5, "hum": 64.0, "soil_raw": 3600, "soil_pct": 40})
        self.assertTrue(res["ok"])
        self.assertTrue(res["sensors"]["online"])
        self.assertEqual(res["sensors"]["soil_pct"], 8)
        self.assertTrue(res["sensors"]["soil_dry"])

    def test_d3_message_manual_only_oled_and_ble_button(self) -> None:
        svc = app_main.UfoYoloCarService(web_ui=None, start_threads=False)
        self.addCleanup(svc.stop)

        # Camera video on round OLED is enabled ONLY in manual mode; MiDaS in autopilot
        self.assertTrue(svc.snapshot()["tft"]["video_active"])
        self.assertFalse(svc.snapshot()["tft"]["midas_active"])
        svc.set_nav_mode("autopilot")
        self.assertFalse(svc.snapshot()["tft"]["video_active"])
        self.assertTrue(svc.snapshot()["tft"]["midas_active"])
        svc.set_nav_mode("route")
        self.assertFalse(svc.snapshot()["tft"]["video_active"])
        self.assertFalse(svc.snapshot()["tft"]["midas_active"])
        svc.set_nav_mode("manual")
        self.assertTrue(svc.snapshot()["tft"]["video_active"])

        # D3 button cycles preset OLED messages & clears at index 0
        svc.on_d3_msg(1)
        self.assertEqual(svc.snapshot()["tft"]["message"], "FIELD OK - READY")
        self.assertEqual(svc.snapshot()["tft"]["d3_count"], 1)
        svc.on_d3_msg(2)
        self.assertEqual(svc.snapshot()["tft"]["message"], "PLANT SCAN ACTIVE")
        svc.on_d3_msg(0)
        self.assertEqual(svc.snapshot()["tft"]["message"], "")

        # Custom web message & FREY removal check
        res_msg = svc.set_tft_message({"message": "ROVER IN SECTOR B"})
        self.assertTrue(res_msg["ok"])
        self.assertEqual(svc.snapshot()["tft"]["message"], "ROVER IN SECTOR B")
        self.assertNotIn("frey", svc.snapshot())

        # General Rover LLM (telemetry fallback & mocked arduino:llm Qwen3.5)
        out_fb = svc.ask_rover_llm("Check rover telemetry", lang="en")
        self.assertTrue(out_fb["ok"])
        self.assertEqual(out_fb["llm"]["status"], "READY_FALLBACK")
        self.assertIn("Live Telemetry Summary", out_fb["llm"]["reply"])

        class _FakeLLM:
            def __init__(self) -> None:
                self.last_prompt = ""

            def chat(self, prompt: str) -> str:
                self.last_prompt = prompt
                return "Rover camera and BLE sensors are nominal; corridor ahead is clear."

        fake = _FakeLLM()
        svc.llm = fake
        out_llm = svc.ask_rover_llm("Is the corridor clear?", lang="hi")
        self.assertTrue(out_llm["ok"])
        self.assertEqual(out_llm["llm"]["status"], "READY")
        self.assertTrue(out_llm["llm"]["llm_used"])
        self.assertIn("Qwen3.5", out_llm["llm"]["llm_model"])
        self.assertIn("corridor ahead is clear", out_llm["llm"]["reply"])
        self.assertIn("Respond in Hindi", fake.last_prompt)
        self.assertIn("Is the corridor clear?", fake.last_prompt)
        cfg_lang = svc.update_config({"lang": "te"})
        self.assertEqual(cfg_lang["config"]["lang"], "te")

        # D3 physical AI button triggers Rover LLM and writes 26-char reply to TFT
        svc.update_config({"lang": "en"})
        svc.on_d3_ai(1)
        for _ in range(40):
            if svc.snapshot()["tft"]["message"] != "AI: THINKING...":
                break
            time.sleep(0.02)
        self.assertEqual(svc.snapshot()["tft"]["message"], "Rover camera and BLE senso")
        cfg_kn = svc.update_config({"lang": "kn"})
        self.assertEqual(cfg_kn["config"]["lang"], "kn")
        # Ensure unsupported language like 'fr' is ignored, then restore 'en'
        cfg_ign = svc.update_config({"lang": "fr"})
        self.assertEqual(cfg_ign["config"]["lang"], "kn")
        svc.update_config({"lang": "en"})

        # Physical button BLE flag decoding (`btn_msg`)
        import struct
        ble_btn = bytes([0xA1, 0x01 | (3 << 2)]) + struct.pack("<hHBHB", 280, 600, 50, 2200, 9)
        dec_btn = host_agent.decode_esp32_ble_mfg(0x4553, ble_btn)
        self.assertIsNotNone(dec_btn)
        self.assertEqual(dec_btn["btn_msg"], 3)

    def test_enhanced_navigation_tuning_and_route_pause(self) -> None:
        svc = app_main.UfoYoloCarService(web_ui=None, start_threads=False)
        self.addCleanup(svc.stop)

        # Avoid sensitivity & roam_mode="hold"
        cmd_hold, ph_hold, _ = app_main.decide_autopilot_step([], 320, 240, roam_mode="hold")
        self.assertEqual(cmd_hold, "stop")
        self.assertEqual(ph_hold, "TARGET WAIT")

        cmd_avd, ph_avd, _ = app_main.decide_autopilot_step(
            [], 320, 240,
            depth_info={"ready": True, "near_center": 0.56, "near_left": 0.25, "near_right": 0.70, "best_dir": "left"},
            avoid_thresh=0.52,
        )
        self.assertEqual(cmd_avd, "left")
        self.assertIn("MIDAS AVD", ph_avd)

        # Route presets, pause/resume, and nav tuning config
        svc.set_route({"preset": "plant_scout", "start": True})
        nav0 = svc.snapshot()["nav"]
        self.assertEqual(nav0["drive_mode"], "route")
        self.assertEqual(nav0["route_preset"], "plant_scout")
        self.assertFalse(nav0["route_paused"])
        self.assertGreater(nav0["route_total_sec"], 0.0)

        p1 = svc.pause_route(True)
        self.assertTrue(p1["ok"])
        self.assertTrue(p1["nav"]["route_paused"])
        p2 = svc.pause_route(False)
        self.assertTrue(p2["ok"])
        self.assertFalse(p2["nav"]["route_paused"])

        tcfg = svc.update_nav_config({"avoid_thresh": 0.55, "roam_mode": "hold", "unstick_sec": 1.6})
        self.assertEqual(tcfg["nav"]["avoid_thresh"], 0.55)
        self.assertEqual(tcfg["nav"]["roam_mode"], "hold")
        self.assertEqual(tcfg["nav"]["unstick_sec"], 1.6)

        # NavMemory: movement verification, blocked cell, goal steering & speed scaling
        mem = app_main.NavMemory()
        mem.update_motion("forward", 0.25, motion_score=0.2, cam_connected=True)
        self.assertFalse(mem.progress_ok)
        mem.update_motion("forward", 0.25, motion_score=3.0, cam_connected=True)
        self.assertTrue(mem.progress_ok)
        self.assertGreater(mem.y, 12.0)
        mem.mark_ahead_blocked(0.0, 1.35)
        self.assertGreaterEqual(len(mem.blocked), 1)
        _c, b_dir, spd = mem.score_sectors([0.2, 0.2, 0.72, 0.2, 0.2], 0.66)
        self.assertLess(spd, 0.6)
        self.assertIn(b_dir, ("left", "right"))

        g_res = svc.set_nav_goal({"x": 16, "y": 20})
        self.assertTrue(g_res["nav"]["memory"]["goal"]["active"])
        self.assertEqual(g_res["nav"]["memory"]["goal"]["x"], 16.0)

        # Safe YOLO follow avoids obstacle between rover & target and holds distance
        dets = [
            {"label": "person", "confidence": 0.9, "bbox": [140, 60, 180, 160]},
            {"label": "chair", "confidence": 0.85, "bbox": [75, 40, 245, 220]},
        ]
        ycmd, yph, _ = app_main.decide_yolo_follow_safe(dets, 320, 240, "person")
        self.assertIn(ycmd, ("left", "right"))
        self.assertIn("YOLO OBS", yph)

        # Telugu & Kannada Plant AI localized verdict
        v_te = host_agent.build_plant_verdict(
            [], {"is_plant": True},
            vit_pred={"is_plant": True, "crop": "Rice", "disease": "Leaf Blast", "display_name": "Rice — Leaf Blast", "verdict": "BAD", "confidence": 0.88, "pct": 88},
            lang="te",
        )
        self.assertIn("చెడిపోయింది", v_te["verdict_label"])
        v_kn = host_agent.build_plant_verdict(
            [], {"is_plant": True},
            vit_pred={"is_plant": True, "crop": "Wheat", "disease": "Healthy", "display_name": "Wheat — Healthy", "verdict": "GOOD", "confidence": 0.90, "pct": 90},
            lang="kn",
        )
        self.assertIn("ಉತ್ತಮ", v_kn["verdict_label"])

    def test_plant_classifier_good_bad_and_foliage(self) -> None:
        # Primary ViT verdict for Corn/Potato/Rice/Wheat + soil alert fusion
        v_good = host_agent.build_plant_verdict(
            [], {"is_plant": True},
            sensors={"online": True, "soil_dry": True, "soil_pct": 18, "temp_c": 30.0},
            vit_pred={"is_plant": True, "crop": "Wheat", "disease": "Healthy", "display_name": "Wheat — Healthy", "verdict": "GOOD", "confidence": 0.91, "pct": 91},
        )
        self.assertEqual(v_good["verdict"], "GOOD")
        self.assertEqual(v_good["plant"], "Wheat")
        self.assertEqual(v_good["model_pack"], "crop_vit_224")
        self.assertIn("Soil ALERT", v_good["recommendation"])

        v_bad = host_agent.build_plant_verdict(
            [], {"is_plant": True},
            vit_pred={"is_plant": True, "crop": "Rice", "disease": "Brown Spot", "display_name": "Rice — Brown Spot", "verdict": "BAD", "confidence": 0.84, "pct": 84},
        )
        self.assertEqual(v_bad["verdict"], "BAD")
        self.assertEqual(v_bad["plant"], "Rice")

        # Foliage gate blocks false-positive plant alerts on dark/non-plant backgrounds
        v_none = host_agent.build_plant_verdict([], {"is_plant": False, "green_pct": 1.6, "stress_pct": 20.9})
        self.assertEqual(v_none["verdict"], "NO_PLANT")
        self.assertEqual(v_none["detections"], [])

        # Foliage fallback: lush green leaf -> GOOD; yellowed leaf -> BAD
        green_leaf = np.full((120, 120, 3), (40, 180, 40), dtype=np.uint8)
        fol_good = host_agent.assess_leaf_foliage_health(green_leaf)
        self.assertTrue(fol_good["is_plant"])
        self.assertEqual(fol_good["verdict"], "GOOD")

        yellow_leaf = np.full((120, 120, 3), (40, 180, 40), dtype=np.uint8)
        yellow_leaf[:, 50:, :] = (20, 195, 210)  # >50% yellow chlorosis / lesion area on green leaf
        fol_bad = host_agent.assess_leaf_foliage_health(yellow_leaf)
        self.assertTrue(fol_bad["is_plant"])
        self.assertEqual(fol_bad["verdict"], "BAD")

        # Other Crop (non-Rice/Wheat/Corn/Potato) still detects disease vs healthy via lesion CV
        v_other_bad = host_agent.build_plant_verdict(
            [], fol_bad,
            vit_pred={"is_plant": False, "verdict": "NO_PLANT", "confidence": 0.92, "pct": 92},
            severity={"severity_pct": 48.0, "severity_tier": "HIGH"},
        )
        self.assertEqual(v_other_bad["plant"], "Other Crop")
        self.assertEqual(v_other_bad["verdict"], "BAD")
        self.assertEqual(v_other_bad["model_pack"], "foliage_lesion_cv")
        v_other_good = host_agent.build_plant_verdict(
            [], fol_good,
            vit_pred={"is_plant": False, "verdict": "NO_PLANT", "confidence": 0.88, "pct": 88},
            severity={"severity_pct": 1.2, "severity_tier": "NONE"},
        )
        self.assertEqual(v_other_good["plant"], "Other Crop")
        self.assertEqual(v_other_good["verdict"], "GOOD")
        self.assertEqual(v_other_good["model_pack"], "foliage_lesion_cv")

        # VPD (Tetens) + Causal 4-way diagnosis + NavMemory Field Health Heatmap
        vpd_val, vpd_st = host_agent.compute_vpd_kpa(34.0, 40.0)
        self.assertGreater(vpd_val, 1.6)
        self.assertEqual(vpd_st, "HIGH")
        c_water = host_agent.compute_causal_diagnosis("BAD", True, {"soil_dry": True, "soil_pct": 18, "vpd_kpa": vpd_val}, lang="en")
        self.assertEqual(c_water["causal_code"], "WATER_STRESS")
        c_dis = host_agent.compute_causal_diagnosis("BAD", True, {"soil_dry": False, "soil_pct": 78, "vpd_kpa": 0.9}, lang="hi")
        self.assertEqual(c_dis["causal_code"], "DISEASE_RISK")
        c_heat = host_agent.compute_causal_diagnosis("GOOD", True, {"soil_dry": False, "soil_pct": 55, "vpd_kpa": vpd_val}, lang="en")
        self.assertEqual(c_heat["causal_code"], "HEAT_WARNING")

        mem = app_main.NavMemory()
        mem.stamp_health("WATER_STRESS", soil_pct=18, vpd_kpa=vpd_val)
        mem.update_motion("forward", 0.5, 5.0, cam_connected=False)
        mem.stamp_health("HEALTHY", soil_pct=55, vpd_kpa=0.9)
        snap = mem.snapshot()
        self.assertEqual(snap["farm_counts"]["WATER_STRESS"], 1)
        self.assertEqual(snap["farm_counts"]["HEALTHY"], 1)
        self.assertIsNotNone(snap["water_saved_pct"])

        # 5G-Slice low_bw_mode & CSV farm report export
        svc_bw = app_main.UfoYoloCarService(web_ui=None, start_threads=False)
        self.addCleanup(svc_bw.stop)
        svc_bw.update_config({"low_bw_mode": True})
        self.assertTrue(svc_bw.snapshot()["low_bw_mode"])
        self.assertEqual(svc_bw.snapshot()["bw_saved_pct"], 93)
        csv_out = svc_bw.export_farm_csv()
        self.assertIn("FREY PRECISION AGRICULTURE FIELD REPORT", csv_out)
        self.assertIn("FIELD_HEATMAP_CELLS", csv_out)

        # Leaf lesion segmentation & infection severity %
        sev_good, _ = host_agent.compute_leaf_severity_metrics(green_leaf)
        self.assertEqual(sev_good["severity_tier"], "NONE")
        sev_bad, mask_bad = host_agent.compute_leaf_severity_metrics(yellow_leaf)
        self.assertGreater(sev_bad["severity_pct"], 40.0)
        self.assertEqual(sev_bad["severity_tier"], "HIGH")
        self.assertIsNotNone(mask_bad)

        # Hugging Face wambugu71/crop_leaf_diseases_vit ONNX model
        if host_agent.CROP_VIT_ONNX_PATH.exists() and host_agent.cv2 is not None:
            vit_net = host_agent.cv2.dnn.readNetFromONNX(str(host_agent.CROP_VIT_ONNX_PATH))
            vit_res = host_agent.classify_crop_vit_224_bgr(vit_net, np.full((240, 320, 3), (35, 160, 40), dtype=np.uint8), use_tta=True)
            self.assertIsNotNone(vit_res)
            self.assertIn(vit_res["verdict"], ("GOOD", "BAD", "NO_PLANT"))
            v_vit = host_agent.build_plant_verdict(
                [], {"is_plant": True, "green_pct": 55.0, "stress_pct": 5.0},
                vit_pred={"is_plant": True, "crop": "Rice", "disease": "Leaf Blast", "display_name": "Rice — Leaf Blast", "verdict": "BAD", "confidence": 0.91, "pct": 91},
            )
            self.assertEqual(v_vit["model_pack"], "crop_vit_224")
            self.assertEqual(v_vit["plant"], "Rice")
            self.assertEqual(v_vit["confidence"], 91)


if __name__ == "__main__":
    unittest.main()
