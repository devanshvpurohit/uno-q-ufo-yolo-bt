(() => {
  const $ = (id) => document.getElementById(id);

  let holdTimer = null;
  let heldCmd = null;
  let cfgDirty = false;
  let btDevicesSig = "";
  let currentRouteSteps = [];
  let routeStepsSig = "";
  let sensorCfgDirty = false;
  let navCfgDirty = false;
  let lastSoilRaw = 0;
  let plantBusy = false;
  let llmBusy = false;
  let lastPlantScans = -1;
  let plantHistSig = "";
  let activeScreen = localStorage.getItem("unoq_screen") || "cockpit";

  async function apiPost(path, body) {
    try {
      const r = await fetch(path, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body || {}),
      });
      return await r.json();
    } catch (_e) {
      return { ok: false };
    }
  }

  function setPill(el, text, cls) {
    if (!el) return;
    el.textContent = text;
    el.className = `pill ${cls}`;
  }

  function applyScreen(tab) {
    activeScreen = tab || "cockpit";
    localStorage.setItem("unoq_screen", activeScreen);
    document.body.dataset.screen = activeScreen;
    document.querySelectorAll(".tab-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.tab === activeScreen);
    });
    document.querySelectorAll(".card[data-screens]").forEach((card) => {
      const allowed = (card.dataset.screens || "").split(/\s+/);
      card.classList.toggle("screen-hidden", !allowed.includes(activeScreen));
    });
  }

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => applyScreen(btn.dataset.tab));
  });
  applyScreen(activeScreen);

  function renderState(s) {
    if (!s || !s.ok) return;

    const nav = s.nav || {};
    const dmode = nav.drive_mode || (s.auto_mode ? "autopilot" : "manual");
    const isAuto = dmode !== "manual";
    setPill(
      $("pill-mode"),
      isAuto ? `${dmode.toUpperCase()} (${nav.phase || "RUN"})` : "MANUAL",
      dmode === "route" ? "warn" : (isAuto ? "ok" : "blue")
    );
    $("btn-mode").textContent = isAuto ? "Switch to MANUAL" : "Switch to AUTO-PILOT";

    const cam = s.camera || {};
    setPill(
      $("pill-cam"),
      `CAM: ${cam.status || "--"} (${cam.fps ?? 0} FPS)`,
      cam.status === "CONNECTED" ? "ok" : "warn"
    );

    const cfg = s.config || {};
    $("cam-stats").textContent = `(${cfg.rotation ?? 270}° • ${cam.source || "rtsp"} • ${cam.size?.[0] || 0}×${cam.size?.[1] || 0})`;

    const tft = s.tft || {};
    const videoLiveOnOled = tft.video_active !== false && dmode === "manual";
    setPill(
      $("pill-tft"),
      videoLiveOnOled ? `OLED: ${tft.fps ?? 0} FPS (VIDEO)` : `OLED: AUTO HUD (CAM OFF)`,
      videoLiveOnOled ? (tft.connected ? "ok" : "blue") : "warn"
    );
    setPill(
      $("oled-gate-pill"),
      videoLiveOnOled ? "OLED CAM: LIVE (MANUAL)" : "OLED CAM: OFF (AUTO)",
      videoLiveOnOled ? "ok" : "warn"
    );
    $("tft-meta").textContent = `OLED Flush: ${tft.flush_ms ?? 0}ms | Wire: ${tft.wire_bytes ?? 0}B | Bad: ${tft.bad_frames ?? 0}`;

    const customMsg = (tft.message || "").trim();
    setPill($("oled-msg-pill"), customMsg || "NONE", customMsg ? "blue" : "");
    $("d3-meta").textContent = `D3 Count: ${tft.d3_count ?? 0} • Video shown in MANUAL mode only`;

    const bt = s.bt || {};
    setPill(
      $("pill-bt"),
      `BT: ${bt.status || "DISCONNECTED"}`,
      bt.status === "CONNECTED" ? "ok" : "warn"
    );
    $("car-byte").textContent = `TX: '${bt.last_byte || "S"}' (${bt.last_command || "stop"})`;
    $("bt-error").textContent = bt.error || (bt.target ? `Target: ${bt.target}` : "");

    if (Array.isArray(bt.devices)) {
      const sig = JSON.stringify(bt.devices);
      if (sig !== btDevicesSig) {
        btDevicesSig = sig;
        const sel = $("bt-select");
        const cur = sel.value;
        sel.innerHTML = '<option value="">Select paired / scanned device...</option>';
        bt.devices.forEach((d) => {
          const opt = document.createElement("option");
          opt.value = d.target;
          opt.textContent = `${d.name} (${d.target})`;
          sel.appendChild(opt);
        });
        if (cur) sel.value = cur;
      }
    }

    document.querySelectorAll(".rot-btn").forEach((b) => {
      b.classList.toggle("active", Number(b.dataset.rot) === Number(cfg.rotation ?? 270));
    });
    document.querySelectorAll(".align-btn").forEach((b) => {
      b.classList.toggle("active", Number(b.dataset.align) === Number(cfg.tft_align_deg ?? 0));
    });
    document.querySelectorAll(".fit-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.fit === (cfg.fit_mode || "fit"));
    });
    if (!cfgDirty) {
      $("inp-rtsp").value = cfg.rtsp_url || "";
      $("inp-target").value = cfg.target_class || "person";
      $("inp-conf").value = cfg.confidence ?? 0.28;
      $("chk-dither").checked = cfg.dither !== false;
      $("chk-yolo").checked = cfg.yolo_enabled !== false;
      $("chk-depth").checked = cfg.depth_enabled !== false;
    }

    const vis = s.vision || {};
    $("vision-ms").textContent = vis.yolo_ms != null ? `YOLO 24/7 • ${vis.yolo_ms}ms (#${vis.yolo_runs ?? 0})` : "YOLO 24/7 -- ms";
    const dets = vis.detections || [];
    $("det-count").textContent = String(dets.length);
    const wrap = $("det-chips");
    if (dets.length === 0) {
      wrap.innerHTML = '<span class="muted">No objects detected</span>';
    } else {
      wrap.innerHTML = dets
        .map((d) => {
          const c = Number(d.confidence || 0);
          const pct = Math.round(c > 1 ? c : c * 100);
          const tgt = d.label === vis.target_class ? " target" : "";
          return `<span class="chip${tgt}">${d.label} ${pct}%</span>`;
        })
        .join("");
    }

    const j = s.joystick || {};
    $("joy-raw").textContent = `X:${j.raw_x ?? 2048} Y:${j.raw_y ?? 2048} SW:${j.sw_down ?? 0}`;
    const dot = $("joy-dot");
    const px = 50 + (Number(j.norm_x || 0) * 38);
    const py = 50 - (Number(j.norm_y || 0) * 38);
    dot.style.left = `${px}%`;
    dot.style.top = `${py}%`;
    dot.classList.toggle("sw", Boolean(j.sw_down));

    renderNav(nav, s.depth || {});
    renderSensors(s.sensors || {});
    renderPlant(s.plant || {});
    renderLlm(s.llm || {});
  }

  function renderNav(nav, depth) {
    const dmode = nav.drive_mode || "manual";
    setPill($("nav-phase-badge"), nav.phase || "IDLE", dmode === "manual" ? "" : (dmode === "route" ? "warn" : "ok"));
    document.querySelectorAll(".nav-mode-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.navmode === dmode);
    });
    document.querySelectorAll(".preset-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.preset === nav.route_preset);
    });

    $("chk-route-loop").checked = nav.route_loop !== false;
    $("chk-route-avoid").checked = nav.route_avoid !== false;

    const pauseBtn = $("btn-route-pause");
    pauseBtn.disabled = dmode !== "route";
    pauseBtn.textContent = nav.route_paused ? "▶ Resume" : "⏸ Pause";
    pauseBtn.classList.toggle("active", Boolean(nav.route_paused));

    const recBtn = $("btn-route-rec");
    recBtn.classList.toggle("danger", Boolean(nav.route_recording));
    recBtn.textContent = nav.route_recording ? "■ Stop Recording" : "● Record";

    const progPct = Math.max(0, Math.min(100, Number(nav.route_progress_pct || 0)));
    $("route-prog-bar").style.width = `${progPct}%`;
    $("route-prog-pct").textContent = `${progPct}%`;
    $("route-prog-label").textContent =
      dmode === "route"
        ? `Leg ${(nav.route_idx ?? 0) + 1}/${(nav.route_steps || []).length} • ${Number(nav.leg_elapsed_sec || 0).toFixed(1)}s / ${Number(nav.leg_dur_sec || 0).toFixed(1)}s`
        : `Route Ready (${Number(nav.route_total_sec || 0).toFixed(1)}s total)`;
    $("route-dur-total").textContent = `${Number(nav.route_total_sec || 0).toFixed(1)}s total`;

    if (!navCfgDirty) {
      const av = Number(nav.avoid_thresh ?? 0.66).toFixed(2);
      $("rng-avoid-thresh").value = av;
      $("lbl-avoid-val").textContent = av;
      $("sel-roam-mode").value = nav.roam_mode || "roam";
      $("inp-unstick-sec").value = nav.unstick_sec ?? 1.35;
    }

    const secs = Array.isArray(depth.sectors) ? depth.sectors : [0, 0, 0, 0, 0];
    secs.forEach((v, i) => {
      const bar = $(`db-${i}`);
      if (!bar) return;
      const pct = Math.max(4, Math.min(100, Math.round(Number(v || 0) * 100)));
      bar.style.width = `${pct}%`;
      bar.style.background = v >= 0.72 ? "#ef4444" : (v >= 0.52 ? "#f59e0b" : "#22c55e");
    });
    $("depth-ms").textContent = depth.ready ? `${depth.ms ?? "--"} ms • ${String(depth.best_dir || "fwd").toUpperCase()}` : (depth.error || "MiDaS loading...");
    $("nav-radar-meta").textContent =
      `Best Corridor: ${String(depth.best_dir || "forward").toUpperCase()} • Wall Trap: ${depth.wall_trap ? "YES" : "Clear"} • Recoveries: ${nav.stuck_recoveries ?? 0}`;

    const steps = Array.isArray(nav.route_steps) ? nav.route_steps : [];
    const activeIdx = dmode === "route" ? Number(nav.route_idx ?? -1) : -1;
    const sig = JSON.stringify({ steps, activeIdx });
    if (sig !== routeStepsSig) {
      routeStepsSig = sig;
      currentRouteSteps = steps.map((x) => ({ ...x }));
      $("route-count").textContent = String(steps.length);
      const list = $("route-list");
      list.innerHTML = steps.length
        ? steps
            .map(
              (st, idx) =>
                `<div class="route-leg${idx === activeIdx ? " running" : ""}">` +
                `<span>${idx + 1}. ${String(st.cmd || "").toUpperCase()} (${Number(st.dur || 0).toFixed(1)}s)</span>` +
                `<div class="row-actions">` +
                `<button class="btn xs leg-act" data-act="up" data-idx="${idx}" type="button">▲</button>` +
                `<button class="btn xs leg-act" data-act="down" data-idx="${idx}" type="button">▼</button>` +
                `<button class="btn xs leg-act" data-act="minus" data-idx="${idx}" type="button">-0.2s</button>` +
                `<button class="btn xs leg-act" data-act="plus" data-idx="${idx}" type="button">+0.2s</button>` +
                `<button class="btn xs leg-act" data-act="del" data-idx="${idx}" type="button">✕</button>` +
                `</div></div>`
            )
            .join("")
        : '<span class="muted">No legs configured</span>';

      list.querySelectorAll(".leg-act").forEach((btn) => {
        btn.addEventListener("click", () => {
          const i = Number(btn.dataset.idx);
          const act = btn.dataset.act;
          if (act === "del") {
            currentRouteSteps.splice(i, 1);
          } else if (act === "up" && i > 0) {
            [currentRouteSteps[i - 1], currentRouteSteps[i]] = [currentRouteSteps[i], currentRouteSteps[i - 1]];
          } else if (act === "down" && i < currentRouteSteps.length - 1) {
            [currentRouteSteps[i + 1], currentRouteSteps[i]] = [currentRouteSteps[i], currentRouteSteps[i + 1]];
          } else if (act === "minus") {
            currentRouteSteps[i].dur = Math.max(0.2, Number((Number(currentRouteSteps[i].dur) - 0.2).toFixed(2)));
          } else if (act === "plus") {
            currentRouteSteps[i].dur = Math.min(15.0, Number((Number(currentRouteSteps[i].dur) + 0.2).toFixed(2)));
          }
          apiPost("/api/nav/route", { steps: currentRouteSteps });
        });
      });
    }
  }

  function renderSensors(sn) {
    const online = Boolean(sn.online);
    const hasTemp = online && sn.dht_ok && sn.temp_c != null;
    const soilPct = Math.max(0, Math.min(100, Number(sn.soil_pct ?? 0)));
    lastSoilRaw = Number(sn.soil_raw || 0);

    setPill(
      $("pill-env"),
      online
        ? `ENV: ${hasTemp ? sn.temp_c + "°C" : "--"} | SOIL ${soilPct}%`
        : "BLE ENV: WAIT ESP32",
      online ? (sn.soil_dry ? "warn" : "ok") : ""
    );

    const srcTag = String(sn.source || "ble").toUpperCase();
    setPill(
      $("sensor-link-badge"),
      online ? `LIVE (${srcTag})` : "BLE STANDBY (ONLY BLUETOOTH)",
      online ? "ok" : "warn"
    );

    const ageTxt = sn.age_sec != null ? `${sn.age_sec}s ago` : "waiting";
    $("sensor-meta").textContent = online
      ? `Node: ${sn.node || "esp32-env-1"} • ${srcTag} • seq #${sn.seq ?? 0} • ${ageTxt}`
      : (sn.error || "Waiting for ESP32 Bluetooth BLE packets");

    $("val-temp").textContent = hasTemp ? `${Number(sn.temp_c).toFixed(1)} °C` : "-- °C";
    $("val-hi").textContent = hasTemp && sn.heat_index_c != null
      ? `Heat Index: ${Number(sn.heat_index_c).toFixed(1)} °C`
      : "Heat Index: -- °C";
    $("val-hum").textContent = online && sn.dht_ok && sn.hum != null ? `${Number(sn.hum).toFixed(1)} %` : "-- %";
    $("val-dht-st").textContent = online ? (sn.dht_ok ? "DHT11: OK" : "DHT11: reading...") : "DHT11: waiting";

    $("val-soil-pct").textContent = online ? `${soilPct} %` : "-- %";
    $("val-soil-bar").style.width = `${online ? soilPct : 0}%`;
    $("val-soil-raw").textContent = online ? `ADC ${lastSoilRaw}` : "ADC --";
    setPill(
      $("val-soil-badge"),
      online ? (sn.soil_state || (sn.soil_dry ? "DRY" : "MOIST")) : "--",
      online ? (sn.soil_dry ? "warn" : "ok") : ""
    );

    if (!sensorCfgDirty) {
      $("inp-soil-dry").value = sn.soil_dry_raw ?? 0;
      $("inp-soil-wet").value = sn.soil_wet_raw ?? 0;
      $("inp-soil-alert").value = sn.soil_alert_pct ?? 30;
      $("chk-ble-sensors").checked = sn.ble_sensors !== false;
    }
  }

  function renderLlm(llm) {
    if (!llm) return;
    const st = llm.status || "STANDBY";
    if (st !== "THINKING") llmBusy = false;
    const thinking = llmBusy || st === "THINKING";
    const cls = thinking ? "warn" : (llm.llm_used ? "ok" : "blue");
    setPill(
      $("llm-model-badge"),
      thinking ? "LLM: THINKING..." : (llm.llm_model ? `${st}: ${llm.llm_model}` : `LLM: ${st}`),
      cls
    );
    $("btn-llm-run").disabled = thinking;
    $("btn-llm-run").textContent = thinking ? "Thinking..." : "Ask Rover AI";
    if (llm.updated_at || llm.error) {
      const latTxt = llm.latency_ms != null ? ` • ${llm.latency_ms}ms` : "";
      $("llm-meta").textContent = llm.error
        ? `${llm.updated_at || ""}${latTxt} • Note: ${llm.error}`
        : `Updated ${llm.updated_at}${latTxt}`;
    }
    if (!thinking && llm.reply) {
      $("llm-reply").textContent = llm.reply;
    }
  }

  function renderPlant(pl) {
    if (!pl) return;
    const v = String(pl.verdict || "WAIT").toUpperCase();
    const plantName = pl.plant || "Standby";
    const conf = Number(pl.confidence || 0);
    const pillCls = v === "GOOD" ? "ok" : (v === "BAD" ? "bad" : (pl.ready ? "blue" : "warn"));

    setPill($("pill-plant"), pl.has_plant ? `${plantName.toUpperCase()}: ${v} (${conf}%)` : "PLANT: STANDBY", pillCls);
    setPill($("plant-verdict-pill"), pl.has_plant ? `${v} • ${conf}%` : (pl.ready ? `READY (${pl.num_classes || 53} CLASSES)` : "LOADING ONNX..."), pillCls);

    $("plant-name").textContent = plantName;
    const pv = $("plant-verdict");
    pv.textContent = v;
    pv.className = `plant-verdict ${v === "GOOD" ? "good" : (v === "BAD" ? "bad" : "wait")}`;
    $("plant-conf").textContent = pl.has_plant ? `${conf}%` : "--%";
    const msTxt = pl.scan_ms != null ? ` • ${pl.scan_ms}ms` : "";
    $("plant-cond").textContent = `Condition: ${pl.condition || "--"}${msTxt}`;
    $("plant-rec").textContent = pl.error || pl.recommendation || "";
    $("chk-plant-watch").checked = Boolean(pl.watch);
    if (pl.pack) $("sel-plant-pack").value = pl.pack;

    const scans = Number(pl.scans || 0);
    if (scans !== lastPlantScans && scans > 0) {
      lastPlantScans = scans;
      $("plant-img").src = `/plant_snap?v=${Date.now()}`;
    }

    const hist = Array.isArray(pl.history) ? pl.history : [];
    const hSig = JSON.stringify(hist);
    if (hSig !== plantHistSig) {
      plantHistSig = hSig;
      $("plant-hist-cnt").textContent = String(hist.length);
      const box = $("plant-hist");
      box.innerHTML = "";
      if (hist.length === 0) {
        box.innerHTML = '<span class="muted">No plant scans logged yet</span>';
      } else {
        hist.slice().reverse().forEach((item) => {
          const el = document.createElement("span");
          el.className = "route-leg";
          el.style.borderColor = item.verdict === "GOOD" ? "rgba(34,197,94,0.55)" : (item.verdict === "BAD" ? "rgba(239,68,68,0.55)" : "var(--border)");
          el.textContent = `[${item.time || ""}] ${item.plant}: ${item.verdict} (${item.confidence}%) — ${item.condition}`;
          box.appendChild(el);
        });
      }
    }
  }

  // Camera Rotation / Fit / YOLO / Depth toggles
  document.querySelectorAll(".rot-btn").forEach((btn) => {
    btn.addEventListener("click", () => apiPost("/api/config", { rotation: Number(btn.dataset.rot) }));
  });
  document.querySelectorAll(".align-btn").forEach((btn) => {
    btn.addEventListener("click", () => apiPost("/api/config", { tft_align_deg: Number(btn.dataset.align) }));
  });
  document.querySelectorAll(".fit-btn").forEach((btn) => {
    btn.addEventListener("click", () => apiPost("/api/config", { fit_mode: btn.dataset.fit }));
  });
  $("chk-dither").addEventListener("change", (ev) => apiPost("/api/config", { dither: ev.target.checked }));
  $("chk-yolo").addEventListener("change", (ev) => apiPost("/api/config", { yolo_enabled: ev.target.checked }));
  $("chk-depth").addEventListener("change", (ev) => apiPost("/api/config", { depth_enabled: ev.target.checked }));

  [$("inp-rtsp"), $("inp-target"), $("inp-conf")].forEach((el) => {
    el.addEventListener("input", () => { cfgDirty = true; });
  });
  $("cam-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    cfgDirty = false;
    await apiPost("/api/config", {
      rtsp_url: $("inp-rtsp").value.trim(),
      target_class: $("inp-target").value.trim() || "person",
      confidence: parseFloat($("inp-conf").value) || 0.28,
    });
  });

  // OLED Custom Message & Quick Presets
  $("oled-msg-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    await apiPost("/api/tft/message", { message: $("inp-oled-msg").value.trim() });
  });
  $("btn-oled-clear").addEventListener("click", async () => {
    $("inp-oled-msg").value = "";
    await apiPost("/api/tft/message", { message: "" });
  });
  document.querySelectorAll(".msg-quick").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const m = btn.dataset.msg || "";
      $("inp-oled-msg").value = m;
      await apiPost("/api/tft/message", { message: m });
    });
  });

  // Auto / Manual & E-STOP
  $("btn-mode").addEventListener("click", () => {
    const isAuto = !$("pill-mode").textContent.startsWith("MANUAL");
    apiPost("/api/nav/mode", { mode: isAuto ? "manual" : "autopilot" });
  });
  $("btn-estop").addEventListener("click", () => {
    stopHoldDrive();
    apiPost("/api/car/command", { command: "stop" });
  });

  // Navigation Mode, Tuning & Route Planner Controls
  document.querySelectorAll(".nav-mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => apiPost("/api/nav/mode", { mode: btn.dataset.navmode }));
  });
  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => apiPost("/api/nav/route", { preset: btn.dataset.preset }));
  });
  $("btn-route-run").addEventListener("click", () => apiPost("/api/nav/route", { start: true }));
  $("btn-route-pause").addEventListener("click", () => apiPost("/api/nav/pause", {}));
  $("btn-route-stop").addEventListener("click", () => apiPost("/api/nav/route", { start: false }));
  $("btn-route-rec").addEventListener("click", () => {
    const isRec = $("btn-route-rec").classList.contains("danger");
    apiPost("/api/nav/record", { recording: !isRec });
  });
  $("chk-route-loop").addEventListener("change", (ev) => apiPost("/api/nav/route", { loop: ev.target.checked }));
  $("chk-route-avoid").addEventListener("change", (ev) => apiPost("/api/nav/route", { avoid: ev.target.checked }));

  $("rng-avoid-thresh").addEventListener("input", (ev) => {
    navCfgDirty = true;
    $("lbl-avoid-val").textContent = Number(ev.target.value).toFixed(2);
  });
  [$("sel-roam-mode"), $("inp-unstick-sec")].forEach((el) => {
    el.addEventListener("input", () => { navCfgDirty = true; });
  });
  $("btn-nav-tune").addEventListener("click", async () => {
    navCfgDirty = false;
    await apiPost("/api/nav/config", {
      avoid_thresh: parseFloat($("rng-avoid-thresh").value) || 0.66,
      roam_mode: $("sel-roam-mode").value,
      unstick_sec: parseFloat($("inp-unstick-sec").value) || 1.35,
    });
  });

  $("btn-leg-add").addEventListener("click", () => {
    const next = currentRouteSteps.concat([
      { cmd: $("sel-leg-cmd").value, dur: parseFloat($("inp-leg-dur").value) || 1.0 },
    ]);
    apiPost("/api/nav/route", { steps: next });
  });
  $("btn-leg-clear").addEventListener("click", () => apiPost("/api/nav/route", { steps: [] }));

  // Bluetooth Controls
  $("bt-select").addEventListener("change", () => {
    if ($("bt-select").value) $("inp-bt-target").value = $("bt-select").value;
  });
  $("btn-scan-bt").addEventListener("click", async () => {
    $("btn-scan-bt").disabled = true;
    await apiPost("/api/bt/scan");
    $("btn-scan-bt").disabled = false;
  });
  $("btn-bt-conn").addEventListener("click", () => {
    apiPost("/api/bt/connect", {
      target: $("inp-bt-target").value.trim(),
      pin: $("inp-bt-pin").value.trim() || "1234",
    });
  });
  $("btn-bt-disc").addEventListener("click", () => apiPost("/api/bt/disconnect"));

  // Joystick Calibration Buttons
  document.querySelectorAll("[data-joy]").forEach((btn) => {
    btn.addEventListener("click", () => apiPost("/api/joy", { action: btn.dataset.joy }));
  });

  // Hold-to-drive D-pad + Keyboard (ignores input fields!)
  function startHoldDrive(cmd) {
    if (heldCmd === cmd) return;
    stopHoldDrive();
    heldCmd = cmd;
    document.querySelectorAll(".dpad-btn").forEach((b) => b.classList.toggle("active", b.dataset.cmd === cmd));
    apiPost("/api/car/command", { command: cmd, hold_sec: 0.45 });
    if (cmd !== "stop") {
      holdTimer = setInterval(() => apiPost("/api/car/command", { command: cmd, hold_sec: 0.45 }), 220);
    }
  }

  function stopHoldDrive(sendStop = true) {
    if (holdTimer) {
      clearInterval(holdTimer);
      holdTimer = null;
    }
    const wasDriving = heldCmd && heldCmd !== "stop";
    heldCmd = null;
    document.querySelectorAll(".dpad-btn").forEach((b) => b.classList.remove("active"));
    if (sendStop && wasDriving) apiPost("/api/car/command", { command: "stop" });
  }

  document.querySelectorAll(".dpad-btn").forEach((btn) => {
    const cmd = btn.dataset.cmd;
    btn.addEventListener("pointerdown", (e) => {
      e.preventDefault();
      startHoldDrive(cmd);
    });
    btn.addEventListener("pointerup", () => stopHoldDrive(cmd !== "stop"));
    btn.addEventListener("pointerleave", () => {
      if (heldCmd === cmd) stopHoldDrive(cmd !== "stop");
    });
  });

  const KEY_MAP = {
    w: "forward", arrowup: "forward",
    s: "backward", arrowdown: "backward",
    a: "left", arrowleft: "left",
    d: "right", arrowright: "right",
    " ": "stop",
  };
  const isTypingTarget = (ev) => ["INPUT", "TEXTAREA", "SELECT"].includes((ev.target && ev.target.tagName) || "");
  window.addEventListener("keydown", (ev) => {
    if (ev.repeat || isTypingTarget(ev)) return;
    const cmd = KEY_MAP[ev.key.toLowerCase()];
    if (cmd) {
      ev.preventDefault();
      startHoldDrive(cmd);
    }
  });
  window.addEventListener("keyup", (ev) => {
    if (isTypingTarget(ev)) return;
    const cmd = KEY_MAP[ev.key.toLowerCase()];
    if (cmd && heldCmd === cmd) {
      ev.preventDefault();
      stopHoldDrive(cmd !== "stop");
    }
  });

  // ESP32 BLE Sensor Config & Soil Dry/Wet Calibration
  [$("inp-soil-dry"), $("inp-soil-wet"), $("inp-soil-alert")].forEach((el) => {
    el.addEventListener("input", () => { sensorCfgDirty = true; });
  });
  $("chk-ble-sensors").addEventListener("change", () => {
    sensorCfgDirty = false;
    apiPost("/api/sensors/config", { ble_sensors: $("chk-ble-sensors").checked });
  });
  $("btn-cal-dry").addEventListener("click", async () => {
    if (lastSoilRaw > 0) {
      sensorCfgDirty = false;
      await apiPost("/api/sensors/config", { soil_dry_raw: lastSoilRaw });
    }
  });
  $("btn-cal-wet").addEventListener("click", async () => {
    if (lastSoilRaw > 0) {
      sensorCfgDirty = false;
      await apiPost("/api/sensors/config", { soil_wet_raw: lastSoilRaw });
    }
  });
  $("sensor-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    sensorCfgDirty = false;
    await apiPost("/api/sensors/config", {
      soil_dry_raw: parseInt($("inp-soil-dry").value, 10) || 0,
      soil_wet_raw: parseInt($("inp-soil-wet").value, 10) || 0,
      soil_alert_pct: parseInt($("inp-soil-alert").value, 10) || 30,
      ble_sensors: $("chk-ble-sensors").checked,
    });
  });

  // Rover AI Advisor (Local LLM)
  async function runRoverLlm(qText) {
    if (llmBusy) return;
    llmBusy = true;
    $("btn-llm-run").disabled = true;
    $("btn-llm-run").textContent = "Thinking...";
    setPill($("llm-model-badge"), "LLM: THINKING...", "warn");
    $("llm-reply").textContent = "Querying local Qwen3.5 LLM with live telemetry...";
    try {
      const q = (qText != null ? qText : $("inp-llm-q").value).trim();
      const res = await apiPost("/api/llm/ask", q ? { question: q, async: true } : { async: true });
      if (res && res.llm) {
        if (res.llm.status !== "THINKING") llmBusy = false;
        renderLlm(res.llm);
      } else {
        llmBusy = false;
        $("llm-reply").textContent = (res && res.error) ? `Error: ${res.error}` : "LLM did not respond.";
      }
    } catch (_e) {
      llmBusy = false;
    }
  }
  $("llm-form").addEventListener("submit", (ev) => {
    ev.preventDefault();
    runRoverLlm(null);
  });
  document.querySelectorAll(".llm-quick").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("inp-llm-q").value = btn.dataset.q || "";
      runRoverLlm(btn.dataset.q || "");
    });
  });

  // Plant Classification AI (Live Cam & Image Upload)
  async function runPlantScan(payload) {
    if (plantBusy) return;
    plantBusy = true;
    $("btn-plant-scan").disabled = true;
    $("btn-plant-scan").textContent = "Scanning...";
    try {
      const res = await apiPost("/api/plant/scan", payload || {});
      if (res && res.plant) {
        renderPlant(res.plant);
      } else if (res && res.error) {
        $("plant-rec").textContent = res.error;
      }
    } finally {
      plantBusy = false;
      $("btn-plant-scan").disabled = false;
      $("btn-plant-scan").textContent = "Scan Live Plant";
    }
  }

  $("btn-plant-scan").addEventListener("click", () => runPlantScan({}));
  $("chk-plant-watch").addEventListener("change", (ev) => {
    apiPost("/api/plant/config", { plant_watch: ev.target.checked });
  });
  $("sel-plant-pack").addEventListener("change", (ev) => {
    apiPost("/api/plant/config", { plant_pack: ev.target.value });
  });
  $("btn-plant-clear").addEventListener("click", async () => {
    const res = await apiPost("/api/plant/clear", {});
    if (res && res.plant) renderPlant(res.plant);
  });
  $("inp-plant-file").addEventListener("change", (ev) => {
    const f = ev.target.files && ev.target.files[0];
    if (!f) return;
    const reader = new FileReader();
    reader.onload = () => {
      runPlantScan({ image_b64: String(reader.result || "") });
    };
    reader.readAsDataURL(f);
    ev.target.value = "";
  });

  // WebSocket + Polling
  if (typeof io === "function") {
    const sock = io();
    sock.on("state", renderState);
  }
  async function poll() {
    try {
      const r = await fetch("/api/state");
      if (r.ok) renderState(await r.json());
    } catch (_e) {
      /* ignore */
    }
  }
  poll();
  setInterval(poll, 800);
})();
