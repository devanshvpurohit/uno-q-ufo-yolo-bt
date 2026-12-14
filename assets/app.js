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
  let lastSensorSeq = -1;
  const sensorTrend = []; // Real packets received in this session (never invented)
  let lastRxTs = 0;
  let plantBusy = false;
  let llmBusy = false;
  let lastPlantScans = -1;
  let plantHistSig = "";
  let lastD3Count = -1;
  let d3PendingToast = false;
  let lastD3LlmAt = "";
  let d3ToastTimer = null;
  let ttsEnabled = localStorage.getItem("unoq_tts") !== "0";
  let surdasMode = localStorage.getItem("unoq_surdas") === "1";
  let lastLlmStatus = "STANDBY";
  let lastSpokenLlmAt = "";
  let lastSurdasObsTs = 0;
  let lastSurdasSceneTs = 0;
  let lastSurdasPlantSig = "";
  let lowBwMode = false;
  let activeScreen = localStorage.getItem("unoq_screen") || "cockpit";
  let activeLang = localStorage.getItem("unoq_lang") || "en";
  let liteMode = localStorage.getItem("unoq_lite_mode") === "1";

  const I18N = {
    en: {
      tab_cockpit: "Home & Drive", tab_vision: "2. Vision AI", tab_nav: "Auto Drive & Map",
      tab_agri: "Crop Health", tab_sensors: "Soil & Weather", tab_diag: "Connections",
      tab_all: "All Panels", estop: "E-STOP (Space)", ask_llm: "Ask Rover AI",
      scan_plant: "Scan Live Plant", good: "GOOD", bad: "BAD", no_plant: "NO_PLANT",
      oled_cam: "OLED CAM: LIVE", oled_midas: "OLED: MIDAS DEPTH", oled_off: "OLED: HUD ONLY",
      hdr_nav: "Navigation Automation & Route Planner", hdr_llm: "Rover AI Advisor (Local LLM • Qwen3.5-0.8B)",
      mode_manual: "MANUAL", mode_yolo: "YOLO FOLLOW", mode_auto: "AUTO-PILOT (MiDaS)", mode_route: "ROUTE PATROL",
      nav_mem_hdr: "Navigation Memory (Click to Set Goal)",
      q_sys: "System Summary", q_crop: "Crop & Soil Advice", q_nav: "Nav Safety Check",
      lite_on: "FARMER MODE: ON", lite_off: "FARMER MODE: OFF",
      hero_scan_t: "Check Crop Health", hero_scan_d: "Scan leaf & check disease",
      hero_ai_t: "Ask AI (TWS Voice)", hero_ai_d: "Hear advice in your language",
      hero_auto_t: "Auto Patrol", hero_soil_lbl: "Field Soil & Air",
      note_cam: "Live view from your rover. Tap 'Switch to AUTO-PILOT' to let it drive safely.",
      note_drive: "Tap and hold arrows (or use WASD / Joystick) to drive. Spacebar stops immediately.",
      note_nav: "Pick Manual to drive yourself, or Auto-Pilot to let the rover avoid obstacles.",
      note_plant: "Point the rover camera at a leaf and tap Scan Live Plant for a simple health check.",
    },
    hi: {
      tab_cockpit: "होम और ड्राइव", tab_vision: "2. विज़न AI", tab_nav: "ऑटो ड्राइव और मैप",
      tab_agri: "फसल स्वास्थ्य", tab_sensors: "मिट्टी और मौसम", tab_diag: "कनेक्शन",
      tab_all: "सभी पैनल", estop: "इमरजेंसी स्टॉप", ask_llm: "रोवर AI से पूछें",
      scan_plant: "पौधा स्कैन करें", good: "अच्छा (GOOD)", bad: "खराब (BAD)", no_plant: "पौधा नहीं",
      oled_cam: "OLED: लाइव कैमरा", oled_midas: "OLED: MiDaS डेप्थ", oled_off: "OLED: केवल HUD",
      hdr_nav: "नेविगेशन ऑटोमेशन और रूट प्लानर", hdr_llm: "रोवर AI सलाहकार (Qwen3.5 LLM)",
      mode_manual: "मैनुअल", mode_yolo: "YOLO फॉलो", mode_auto: "ऑटो-पायलट (MiDaS)", mode_route: "रूट पेट्रोल",
      nav_mem_hdr: "नेविगेशन मेमोरी (लक्ष्य सेट करने के लिए क्लिक करें)",
      q_sys: "सिस्टम सारांश", q_crop: "फसल और मिट्टी सलाह", q_nav: "नेविगेशन सुरक्षा जांच",
      lite_on: "किसान मोड: चालू", lite_off: "किसान मोड: बंद",
      hero_scan_t: "फसल जांचें", hero_scan_d: "पत्ता स्कैन करें और रोग देखें",
      hero_ai_t: "AI से पूछें (TWS आवाज़)", hero_ai_d: "अपनी भाषा में सलाह सुनें",
      hero_auto_t: "ऑटो पेट्रोल", hero_soil_lbl: "खेत की मिट्टी और हवा",
      note_cam: "रोवर का लाइव कैमरा। गोल स्क्रीन पर देखने के लिए OLED CAM दबाएं।",
      note_drive: "चलाने के लिए तीर दबाकर रखें (या WASD / जॉयस्टिक)। स्पेसबार से तुरंत रुकें।",
      note_nav: "खुद चलाने के लिए मैनुअल चुनें, या बाधाओं से बचने के लिए ऑटो-पायलट चुनें।",
      note_plant: "पत्ते की ओर कैमरा करें और जांच के लिए 'पौधा स्कैन करें' दबाएं।",
    },
    te: {
      tab_cockpit: "హోమ్ & డ్రైవ్", tab_vision: "2. విజన్ AI", tab_nav: "ఆటో డ్రైవ్ & మ్యాప్",
      tab_agri: "పంట ఆరోగ్యం", tab_sensors: "నేల & వాతావరణం", tab_diag: "కనెక్షన్లు",
      tab_all: "అన్ని ప్యానెల్స్", estop: "అత్యవసర స్టాప్", ask_llm: "రోవర్ AI ని అడగండి",
      scan_plant: "మొక్కను స్కాన్ చేయండి", good: "బాగుంది (GOOD)", bad: "చెడిపోయింది (BAD)", no_plant: "మొక్క లేదు",
      oled_cam: "OLED: లైవ్ కెమెరా", oled_midas: "OLED: MiDaS డెప్త్", oled_off: "OLED: HUD మాత్రమే",
      hdr_nav: "నావిగేషన్ ఆటోమేషన్ & రూట్ ప్లానర్", hdr_llm: "రోవర్ AI సలహాదారు (Qwen3.5 LLM)",
      mode_manual: "మాన్యువల్", mode_yolo: "YOLO ఫాలో", mode_auto: "ఆటో-పైలట్ (MiDaS)", mode_route: "రూట్ పెట్రోల్",
      nav_mem_hdr: "నావిగేషన్ మెమరీ (లక్ష్యాన్ని సెట్ చేయడానికి క్లిక్ చేయండి)",
      q_sys: "సిస్టమ్ సారాంశం", q_crop: "పంట & నేల సలహా", q_nav: "నావిగేషన్ భద్రత తనిఖీ",
      lite_on: "రైతు మోడ్: ఆన్", lite_off: "రైతు మోడ్: ఆఫ్",
      hero_scan_t: "పంటను తనిఖీ చేయండి", hero_scan_d: "ఆకు స్కాన్ చేసి వ్యాధి చూడండి",
      hero_ai_t: "AI ని అడగండి (TWS వాయిస్)", hero_ai_d: "మీ భాషలో సలహా వినండి",
      hero_auto_t: "ఆటో పెట్రోల్", hero_soil_lbl: "నేల & గాలి స్థితి",
      note_cam: "రోవర్ లైవ్ కెమెరా. గుండ్రని స్క్రీన్‌పై చూడటానికి OLED CAM నొక్కండి.",
      note_drive: "నడపడానికి బాణాలు నొక్కి పట్టుకోండి (లేదా WASD / జాయ్‌స్టిక్). స్పేస్‌బార్‌తో ఆపండి.",
      note_nav: "మీరే నడపడానికి మాన్యువల్ ఎంచుకోండి, లేదా ఆటో-పైలట్ ఎంచుకోండి.",
      note_plant: "ఆకు వైపు కెమెరా ఉంచి 'మొక్కను స్కాన్ చేయండి' నొక్కండి.",
    },
    kn: {
      tab_cockpit: "ಹೋಮ್ & ಡ್ರೈವ್", tab_vision: "2. ವಿಷನ್ AI", tab_nav: "ಆಟೋ ಡ್ರೈವ್ & ಮ್ಯಾಪ್",
      tab_agri: "ಬೆಳೆ ಆರೋಗ್ಯ", tab_sensors: "ಮಣ್ಣು & ಹವಾಮಾನ", tab_diag: "ಸಂಪರ್ಕಗಳು",
      tab_all: "ಎಲ್ಲಾ ಪ್ಯಾನೆಲ್‌ಗಳು", estop: "ತುರ್ತು ನಿಲುಗಡೆ", ask_llm: "ರೋವರ್ AI ಕೇಳಿ",
      scan_plant: "ಸಸ್ಯ ಸ್ಕ್ಯಾನ್ ಮಾಡಿ", good: "ಉತ್ತಮ (GOOD)", bad: "ಹಾನಿ (BAD)", no_plant: "ಸಸ್ಯ ಇಲ್ಲ",
      oled_cam: "OLED: ಲೈವ್ ಕ್ಯಾಮೆರಾ", oled_midas: "OLED: MiDaS ಡೆಪ್ತ್", oled_off: "OLED: HUD ಮಾತ್ರ",
      hdr_nav: "ನ್ಯಾವಿಗೇಶನ್ ಆಟೋಮೇಷನ್ ಮತ್ತು ರೂಟ್ ಪ್ಲಾನರ್", hdr_llm: "ರೋವರ್ AI ಸಲಹೆಗಾರ (Qwen3.5 LLM)",
      mode_manual: "ಮ್ಯಾನ್ಯುವಲ್", mode_yolo: "YOLO ಫಾಲೋ", mode_auto: "ಆಟೋ-ಪೈಲಟ್ (MiDaS)", mode_route: "ರೂಟ್ ಪೆಟ್ರೋಲ್",
      nav_mem_hdr: "ನ್ಯಾವಿಗೇಶನ್ ಮೆಮೊರಿ (ಗುರಿ ಹೊಂದಿಸಲು ಕ್ಲಿಕ್ ಮಾಡಿ)",
      q_sys: "ಸಿಸ್ಟಮ್ ಸಾರಾಂಶ", q_crop: "ಬೆಳೆ ಮತ್ತು ಮಣ್ಣಿನ ಸಲಹೆ", q_nav: "ನ್ಯಾವಿಗೇಶನ್ ಸುರಕ್ಷತೆ ಪರಿಶೀಲನೆ",
      lite_on: "ರೈತ ಮೋಡ್: ಆನ್", lite_off: "ರೈತ ಮೋಡ್: ಆಫ್",
      hero_scan_t: "ಬೆಳೆ ಪರೀಕ್ಷಿಸಿ", hero_scan_d: "ಎಲೆ ಸ್ಕ್ಯಾನ್ ಮಾಡಿ ರೋಗ ನೋಡಿ",
      hero_ai_t: "AI ಕೇಳಿ (TWS ಧ್ವನಿ)", hero_ai_d: "ನಿಮ್ಮ ಭಾಷೆಯಲ್ಲಿ ಸಲಹೆ ಕೇಳಿ",
      hero_auto_t: "ಆಟೋ ಪೆಟ್ರೋಲ್", hero_soil_lbl: "ಮಣ್ಣು ಮತ್ತು ಹವಾಮಾನ",
      note_cam: "ರೋವರ್ ಲೈವ್ ಕ್ಯಾಮೆರಾ. ವೃತ್ತಾಕಾರದ ಪರದೆಯಲ್ಲಿ ನೋಡಲು OLED CAM ಒತ್ತಿರಿ.",
      note_drive: "ಚಲಿಸಲು ಬಾಣಗಳನ್ನು ಒತ್ತಿ ಹಿಡಿಯಿರಿ (ಅಥವಾ WASD / ಜಾಯ್‌ಸ್ಟಿಕ್). ಸ್ಪೇಸ್‌ಬಾರ್ ನಿಲ್ಲಿಸುತ್ತದೆ.",
      note_nav: "ನೀವೇ ಚಲಾಯಿಸಲು ಮ್ಯಾನ್ಯುವಲ್ ಆಯ್ಕೆಮಾಡಿ, ಅಥವಾ ಆಟೋ-ಪೈಲಟ್ ಆಯ್ಕೆಮಾಡಿ.",
      note_plant: "ಎಲೆಯ ಕಡೆಗೆ ಕ್ಯಾಮೆರಾ ಹಿಡಿದು 'ಸಸ್ಯ ಸ್ಕ್ಯಾನ್ ಮಾಡಿ' ಒತ್ತಿರಿ.",
    },
  };

  const SPEECH_LOCALE = { en: "en-IN", hi: "hi-IN", te: "te-IN", kn: "kn-IN" };
  const AI_THINKING_SPEECH = {
    en: "AI is thinking. Analyzing rover telemetry and crop health.",
    hi: "एआई सोच रहा है। रोवर और फसल की जानकारी की जांच हो रही है।",
    te: "ఏఐ ఆలోచిస్తోంది. రోవర్ మరియు పంట సమాచారాన్ని పరిశీలిస్తోంది.",
    kn: "ಎಐ ಯೋಚಿಸುತ್ತಿದೆ. ರೋವರ್ ಮತ್ತು ಬೆಳೆ ಮಾಹಿತಿಯನ್ನು ಪರಿಶೀಲಿಸುತ್ತಿದೆ.",
  };

  let twsAudioCtx = null;
  let cachedVoices = [];
  function refreshTwsVoices() {
    try {
      if (typeof window !== "undefined" && "speechSynthesis" in window && window.speechSynthesis.getVoices) {
        cachedVoices = window.speechSynthesis.getVoices() || [];
      }
    } catch (_e) {}
  }
  refreshTwsVoices();
  if (typeof window !== "undefined" && "speechSynthesis" in window) {
    try { window.speechSynthesis.onvoiceschanged = refreshTwsVoices; } catch (_e) {}
  }

  function unlockTwsAudio() {
    try {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (AC && !twsAudioCtx) twsAudioCtx = new AC();
      if (twsAudioCtx && twsAudioCtx.state === "suspended") twsAudioCtx.resume();
    } catch (_e) {}
    refreshTwsVoices();
  }
  window.addEventListener("pointerdown", unlockTwsAudio, { once: true, passive: true });
  window.addEventListener("keydown", unlockTwsAudio, { once: true, passive: true });

  function playTwsChime(isReady, panVal = 0.0) {
    if (!ttsEnabled) return;
    try {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return;
      if (!twsAudioCtx) twsAudioCtx = new AC();
      if (twsAudioCtx.state === "suspended") twsAudioCtx.resume();
      const now = twsAudioCtx.currentTime;
      const freqs = isReady ? [587.33, 880.0] : [440.0, 523.25];
      let dest = twsAudioCtx.destination;
      if (panVal !== 0.0 && typeof twsAudioCtx.createStereoPanner === "function") {
        const panner = twsAudioCtx.createStereoPanner();
        panner.pan.setValueAtTime(Math.max(-1, Math.min(1, panVal)), now);
        panner.connect(twsAudioCtx.destination);
        dest = panner;
      }
      freqs.forEach((f, idx) => {
        const osc = twsAudioCtx.createOscillator();
        const gain = twsAudioCtx.createGain();
        osc.type = "sine";
        osc.frequency.setValueAtTime(f, now + idx * 0.11);
        gain.gain.setValueAtTime(0.001, now + idx * 0.11);
        gain.gain.exponentialRampToValueAtTime(0.12, now + idx * 0.11 + 0.02);
        gain.gain.exponentialRampToValueAtTime(0.001, now + idx * 0.11 + 0.18);
        osc.connect(gain);
        gain.connect(dest);
        osc.start(now + idx * 0.11);
        osc.stop(now + idx * 0.11 + 0.2);
      });
    } catch (_e) {}
  }

  let speakTimer = null;
  function speakMotherTongue(text, langCode, isReady = false, fallbackEn = "", panVal = 0.0) {
    if (!ttsEnabled || !text || typeof window === "undefined") return;
    playTwsChime(isReady, panVal);
    if (!("speechSynthesis" in window)) return;
    try {
      const synth = window.speechSynthesis;
      if (speakTimer) { clearTimeout(speakTimer); speakTimer = null; }
      if (synth.speaking || synth.pending) synth.cancel();
      refreshTwsVoices();

      const stripMd = (s) => String(s || "")
        .replace(/\[.*?\]/g, " ")
        .replace(/[*_`#>]+/g, " ")
        .replace(/(\d+)\s*kPa/gi, "$1 k p a")
        .replace(/(\d+)\s*°C/gi, "$1 degrees")
        .replace(/(\d+)\s*%/g, "$1 percent")
        .replace(/\s+/g, " ")
        .trim()
        .slice(0, 300);

      let cleanTxt = stripMd(text);
      const loc = SPEECH_LOCALE[langCode] || "en-IN";
      const prefix = loc.split("-")[0].toLowerCase();
      const nativeMatch = cachedVoices.find((v) => v.lang && v.lang.toLowerCase() === loc.toLowerCase())
        || cachedVoices.find((v) => v.lang && v.lang.toLowerCase().startsWith(prefix));
      const enMatch = cachedVoices.find((v) => v.lang && v.lang.toLowerCase() === "en-in")
        || cachedVoices.find((v) => v.lang && v.lang.toLowerCase().startsWith("en"));

      let chosenVoice = nativeMatch;
      let chosenLang = nativeMatch ? nativeMatch.lang : loc;
      const hasNonAscii = /[^\x00-\x7F]/.test(cleanTxt);
      if (!nativeMatch && prefix !== "en" && hasNonAscii) {
        const fb = stripMd(fallbackEn || AI_THINKING_SPEECH.en);
        if (fb) cleanTxt = fb;
        chosenVoice = enMatch || null;
        chosenLang = enMatch ? enMatch.lang : "en-IN";
      } else if (!chosenVoice && enMatch && !hasNonAscii) {
        chosenVoice = enMatch;
        chosenLang = enMatch.lang;
      }

      const utter = new SpeechSynthesisUtterance(cleanTxt);
      utter.lang = chosenLang;
      if (chosenVoice) utter.voice = chosenVoice;
      utter.rate = 1.0;
      const pill = $("tts-speaking-pill");
      utter.onstart = () => {
        if (pill) {
          pill.textContent = `🔊 TWS: ${chosenLang}`;
          pill.style.display = "inline-flex";
        }
      };
      utter.onend = () => { if (pill) pill.style.display = "none"; };
      utter.onerror = () => { if (pill) pill.style.display = "none"; };
      speakTimer = setTimeout(() => {
        try { synth.speak(utter); } catch (_e) {}
      }, 70);
    } catch (_e) {
      // Ignore browser autoplay/speech synthesis restrictions
    }
  }

  function applyTtsState(flag) {
    ttsEnabled = !!flag;
    localStorage.setItem("unoq_tts", ttsEnabled ? "1" : "0");
    const btn = $("btn-tts-toggle");
    if (btn) {
      btn.classList.toggle("is-on", ttsEnabled);
      btn.textContent = ttsEnabled ? "TWS VOICE: ON" : "TWS VOICE: OFF";
    }
    if (!ttsEnabled && typeof window !== "undefined" && "speechSynthesis" in window) {
      try { window.speechSynthesis.cancel(); } catch (_e) {}
      if ($("tts-speaking-pill")) $("tts-speaking-pill").style.display = "none";
    }
  }
  if ($("btn-tts-toggle")) {
    $("btn-tts-toggle").addEventListener("click", () => {
      unlockTwsAudio();
      applyTtsState(!ttsEnabled);
      if (ttsEnabled) speakMotherTongue(AI_THINKING_SPEECH[activeLang] || AI_THINKING_SPEECH.en, activeLang, true, AI_THINKING_SPEECH.en);
    });
  }
  if ($("btn-tts-test")) {
    $("btn-tts-test").addEventListener("click", () => {
      unlockTwsAudio();
      speakMotherTongue(AI_THINKING_SPEECH[activeLang] || AI_THINKING_SPEECH.en, activeLang, true, AI_THINKING_SPEECH.en);
    });
  }
  if ($("btn-tts-speak-reply")) {
    $("btn-tts-speak-reply").addEventListener("click", () => {
      unlockTwsAudio();
      const txt = ($("llm-reply") && $("llm-reply").textContent) || "";
      if (txt) speakMotherTongue(txt, activeLang, true, txt);
    });
  }
  applyTtsState(ttsEnabled);

  const FARM_GUARD_CLASSES = new Set([
    "person", "cow", "horse", "sheep", "dog", "cat", "bird",
    "elephant", "bear", "zebra", "giraffe", "bicycle", "motorcycle", "car", "truck",
  ]);
  const FARM_GUARD_MSG = {
    en: (lbl, side) => `Alert! ${lbl} approaching ${side} of your farm!`,
    hi: (lbl, side) => `सावधान! खेत के पास ${lbl} आ रहा है!`,
    te: (lbl, side) => `హెచ్చరిక! పొలం దగ్గరకు ${lbl} వస్తోంది!`,
    kn: (lbl, side) => `ಎಚ್ಚರಿಕೆ! ಹೊಲದ ಹತ್ತಿರ ${lbl} ಬರುತ್ತಿದೆ!`,
  };
  const FARM_PROX_MSG = {
    en: (side) => `Alert! Movement approaching ${side} of your farm!`,
    hi: (side) => `सावधान! खेत के पास कोई आ रहा है!`,
    te: (side) => `హెచ్చరిక! పొలం దగ్గరకు ఏదో వస్తోంది!`,
    kn: (side) => `ಎಚ್ಚರಿಕೆ! ಹೊಲದ ಹತ್ತಿರ ಏನೋ ಬರುತ್ತಿದೆ!`,
  };

  function applySurdasMode(flag) {
    surdasMode = !!flag;
    localStorage.setItem("unoq_surdas", surdasMode ? "1" : "0");
    document.body.classList.toggle("surdas-mode", surdasMode);
    const btn = $("btn-surdas-mode");
    if (btn) {
      btn.classList.toggle("is-on", surdasMode);
      btn.textContent = surdasMode ? "🚨 FARM GUARD: ON" : "🚨 FARM GUARD: OFF";
    }
    if (surdasMode && !ttsEnabled) applyTtsState(true);
  }
  if ($("btn-surdas-mode")) {
    $("btn-surdas-mode").addEventListener("click", () => {
      unlockTwsAudio();
      applySurdasMode(!surdasMode);
      if (surdasMode) {
        speakMotherTongue(
          "Farm Guard enabled. You will be alerted when animals or people approach your farm.",
          activeLang,
          true,
          "Farm Guard enabled."
        );
      }
    });
  }
  if ($("btn-low-bw")) {
    $("btn-low-bw").addEventListener("click", () => apiPost("/api/config", { low_bw_mode: !lowBwMode }));
  }
  applySurdasMode(surdasMode);

  if ($("btn-hero-scan")) {
    $("btn-hero-scan").addEventListener("click", () => {
      unlockTwsAudio();
      applyScreen("agriculture");
      if ($("btn-plant-scan")) $("btn-plant-scan").click();
    });
  }
  if ($("btn-hero-ai")) {
    $("btn-hero-ai").addEventListener("click", () => {
      unlockTwsAudio();
      speakMotherTongue(AI_THINKING_SPEECH[activeLang] || AI_THINKING_SPEECH.en, activeLang, false);
      apiPost("/api/llm", {
        question: "Give simple farmer advice based on current crop health, soil moisture, VPD, and rover status.",
        lang: activeLang,
        async: true,
      });
    });
  }
  if ($("btn-hero-auto")) {
    $("btn-hero-auto").addEventListener("click", () => {
      if ($("btn-mode")) $("btn-mode").click();
    });
  }

  function tr(key) {
    return (I18N[activeLang] && I18N[activeLang][key]) || I18N.en[key] || key;
  }

  function applyLang(lang) {
    activeLang = I18N[lang] ? lang : "en";
    localStorage.setItem("unoq_lang", activeLang);
    if ($("sel-lang")) $("sel-lang").value = activeLang;
    document.querySelectorAll("[data-i18n]").forEach((el) => {
      el.textContent = tr(el.dataset.i18n);
    });
    if ($("btn-estop")) $("btn-estop").textContent = tr("estop");
    if ($("btn-lite-mode")) $("btn-lite-mode").textContent = tr(liteMode ? "lite_on" : "lite_off");
    if ($("btn-llm-run") && !$("btn-llm-run").disabled) $("btn-llm-run").textContent = tr("ask_llm");
    if ($("btn-plant-scan") && !$("btn-plant-scan").disabled) $("btn-plant-scan").textContent = tr("scan_plant");
  }

  if ($("sel-lang")) {
    $("sel-lang").addEventListener("change", (ev) => {
      applyLang(ev.target.value);
      apiPost("/api/config", { lang: activeLang });
    });
  }
  applyLang(activeLang);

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

  function showD3Toast(text, isReady) {
    const el = $("d3-toast");
    if (!el) return;
    el.textContent = text;
    el.classList.toggle("ready", !!isReady);
    el.classList.add("visible");
    if (d3ToastTimer) clearTimeout(d3ToastTimer);
    d3ToastTimer = setTimeout(() => el.classList.remove("visible"), isReady ? 6000 : 4500);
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
  document.querySelectorAll(".collapse-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const card = btn.closest(".card");
      if (!card) return;
      const collapsed = card.classList.toggle("collapsed");
      btn.textContent = collapsed ? "▶" : "▼";
    });
  });
  applyScreen(activeScreen);

  function applyLiteMode(flag) {
    liteMode = !!flag;
    localStorage.setItem("unoq_lite_mode", liteMode ? "1" : "0");
    document.body.classList.toggle("lite-mode", liteMode);
    const btn = $("btn-lite-mode");
    if (btn) {
      btn.classList.toggle("is-lite", liteMode);
      btn.textContent = tr(liteMode ? "lite_on" : "lite_off");
    }
    if (liteMode && (activeScreen === "vision" || activeScreen === "all")) {
      applyScreen("cockpit");
    }
  }
  if ($("btn-lite-mode")) {
    $("btn-lite-mode").addEventListener("click", () => applyLiteMode(!liteMode));
  }
  applyLiteMode(liteMode);

  function updateClock() {
    if ($("clock-live")) {
      $("clock-live").textContent = new Date().toLocaleTimeString([], { hour12: false });
    }
    if ($("conn-banner")) {
      const lost = lastRxTs > 0 && (Date.now() - lastRxTs) > 4000;
      $("conn-banner").classList.toggle("visible", lost);
    }
  }
  setInterval(updateClock, 1000);
  updateClock();

  function renderState(s) {
    if (!s || !s.ok) return;
    lastRxTs = Date.now();
    if ($("conn-banner")) $("conn-banner").classList.remove("visible");

    const nav = s.nav || {};
    const dmode = nav.drive_mode || (s.auto_mode ? "autopilot" : "manual");
    const isAuto = dmode !== "manual";
    setPill(
      $("pill-mode"),
      isAuto ? `${dmode.toUpperCase()} (${nav.phase || "RUN"})` : "MANUAL",
      dmode === "route" ? "warn" : (isAuto ? "ok" : "blue")
    );
    $("btn-mode").textContent = isAuto ? "Switch to MANUAL" : "Switch to AUTO-PILOT";
    if ($("drive-speed-pill")) $("drive-speed-pill").textContent = `${nav.speed_pct ?? 100}%`;

    const cam = s.camera || {};
    setPill(
      $("pill-cam"),
      `CAM: ${cam.status || "--"} (${cam.fps ?? 0} FPS)`,
      cam.status === "CONNECTED" ? "ok" : "warn"
    );

    const cfg = s.config || {};
    lowBwMode = Boolean(s.low_bw_mode || cfg.low_bw_mode);
    if ($("btn-low-bw")) {
      $("btn-low-bw").classList.toggle("is-on", lowBwMode);
      $("btn-low-bw").textContent = lowBwMode ? `5G SLICE: ON (${s.bw_saved_pct || 93}% SAVED)` : "5G SLICE: OFF";
    }
    $("cam-stats").textContent = `${cfg.rotation ?? 270}° • ${cam.size?.[0] || 0}×${cam.size?.[1] || 0}`;

    const tft = s.tft || {};
    const hostOk = Boolean(s.host_connected);
    setPill(
      $("pill-unoq"),
      hostOk && tft.connected ? "UNO Q: ONLINE" : (hostOk ? "UNO Q: NO MCU" : "UNO Q: HOST OFF"),
      hostOk && tft.connected ? "ok" : "warn"
    );
    if ($("side-link-st")) $("side-link-st").textContent = "LIVE (:7000)";
    if ($("side-host-st")) $("side-host-st").textContent = hostOk ? "ACTIVE" : "OFFLINE";
    if ($("side-mcu-st")) $("side-mcu-st").textContent = tft.connected ? `${tft.fps ?? 0} FPS` : "WAIT";

    const visOn = cfg.yolo_enabled !== false;
    setPill(
      $("pill-yolo"),
      visOn ? `YOLO: ${s.vision?.yolo_ms != null ? s.vision.yolo_ms + "ms" : "READY"}` : "YOLO: OFF",
      visOn && cam.status === "CONNECTED" ? "ok" : (visOn ? "blue" : "")
    );
    const videoLiveOnOled = tft.video_active !== false && dmode === "manual";
    const midasLiveOnOled = Boolean(tft.midas_active) || dmode === "autopilot";
    setPill(
      $("pill-tft"),
      videoLiveOnOled ? `OLED: ${tft.fps ?? 0} FPS (VIDEO)` : (midasLiveOnOled ? `OLED: ${tft.fps ?? 0} FPS (MIDAS)` : `OLED: AUTO HUD (CAM OFF)`),
      (videoLiveOnOled || midasLiveOnOled) ? (tft.connected ? "ok" : "blue") : "warn"
    );
    setPill(
      $("oled-gate-pill"),
      videoLiveOnOled ? tr("oled_cam") : (midasLiveOnOled ? tr("oled_midas") : tr("oled_off")),
      videoLiveOnOled ? "ok" : (midasLiveOnOled ? "blue" : "warn")
    );
    $("tft-meta").textContent = `OLED Flush: ${tft.flush_ms ?? 0}ms | Wire: ${tft.wire_bytes ?? 0}B | Bad: ${tft.bad_frames ?? 0}`;

    const customMsg = (tft.message || "").trim();
    setPill($("oled-msg-pill"), customMsg || "NONE", customMsg ? "blue" : "");
    const d3Count = Number(tft.d3_count ?? 0);
    $("d3-meta").textContent = `D3 Count: ${d3Count} • Video in MANUAL • MiDaS in AUTOPILOT`;
    if (lastD3Count < 0) {
      lastD3Count = d3Count;
      lastD3LlmAt = (s.llm && s.llm.updated_at) || "";
    } else if (d3Count > lastD3Count) {
      lastD3Count = d3Count;
      d3PendingToast = true;
      showD3Toast("AI button is pressed — Running Rover AI...", false);
    }
    if (d3PendingToast) {
      $("d3-meta").textContent = `AI button is pressed • D3 Count: ${d3Count}`;
    }
    if (d3PendingToast && s.llm && s.llm.updated_at && s.llm.updated_at !== lastD3LlmAt && s.llm.status !== "THINKING") {
      lastD3LlmAt = s.llm.updated_at;
      d3PendingToast = false;
      const snip = String(s.llm.reply || "Ready").replace(/\s+/g, " ").slice(0, 100);
      showD3Toast(`D3 AI Reply: ${snip}`, true);
    }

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
      if (surdasMode && (Date.now() - lastSurdasSceneTs) > 5500) {
        const intruder = dets.find((d) => {
          const c = Number(d.confidence || 0);
          const pct = c > 1 ? c : c * 100;
          return pct >= 35 && FARM_GUARD_CLASSES.has(String(d.label || "").toLowerCase());
        }) || dets.find((d) => {
          const c = Number(d.confidence || 0);
          return (c > 1 ? c : c * 100) >= 50;
        });
        if (intruder && intruder.label) {
          lastSurdasSceneTs = Date.now();
          const cx = Number(intruder.cx != null ? intruder.cx : 0.5);
          const side = cx < 0.38 ? "left" : (cx > 0.62 ? "right" : "front");
          const pan = cx < 0.38 ? -0.85 : (cx > 0.62 ? 0.85 : 0.0);
          const lbl = String(intruder.label);
          const fn = FARM_GUARD_MSG[activeLang] || FARM_GUARD_MSG.en;
          const msg = fn(lbl, side);
          showD3Toast(`🚨 FARM GUARD: ${lbl.toUpperCase()} approaching (${side})!`, false);
          speakMotherTongue(msg, activeLang, false, FARM_GUARD_MSG.en(lbl, side), pan);
        }
      }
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
    const bdir = String(depth.best_dir || "forward");
    $("nav-radar-meta").textContent =
      `Best: ${bdir.toUpperCase()} • Wall Trap: ${depth.wall_trap ? "YES" : "Clear"} • Speed: ${nav.speed_pct ?? 100}% • Escapes: ${nav.stuck_recoveries ?? 0}`;
    if (surdasMode && (Number(depth.near_center || 0) >= 0.72 || Number(depth.near_left || 0) >= 0.78 || Number(depth.near_right || 0) >= 0.78)) {
      const nowMs = Date.now();
      if ((nowMs - lastSurdasObsTs) > 5000 && (nowMs - lastSurdasSceneTs) > 2500) {
        lastSurdasObsTs = nowMs;
        const nl = Number(depth.near_left || 0);
        const nr = Number(depth.near_right || 0);
        const side = nl > nr + 0.08 ? "left" : (nr > nl + 0.08 ? "right" : "front");
        const pan = side === "left" ? -0.85 : (side === "right" ? 0.85 : 0.0);
        const msgFn = FARM_PROX_MSG[activeLang] || FARM_PROX_MSG.en;
        showD3Toast(`🚨 FARM GUARD: Approach detected (${side})!`, false);
        speakMotherTongue(msgFn(side), activeLang, false, FARM_PROX_MSG.en(side), pan);
      }
    }

    renderNavMemory(nav.memory || {}, nav.speed_pct ?? 100);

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
    if ($("val-vpd")) {
      $("val-vpd").textContent = (online && sn.vpd_kpa != null) ? `${Number(sn.vpd_kpa).toFixed(2)} kPa` : "-- kPa";
    }
    if ($("hero-soil-val")) {
      if (!online) {
        $("hero-soil-val").textContent = "Waiting for ESP32 sensor...";
      } else {
        const sLabel = sn.soil_dry ? "Needs Water!" : "Good";
        const tTxt = hasTemp ? ` • ${Number(sn.temp_c).toFixed(0)}°C` : "";
        $("hero-soil-val").textContent = `Soil: ${soilPct}% (${sLabel})${tTxt}`;
      }
    }

    $("val-soil-pct").textContent = online ? `${soilPct} %` : "-- %";
    $("val-soil-bar").style.width = `${online ? soilPct : 0}%`;
    $("val-soil-raw").textContent = online ? `ADC ${lastSoilRaw}` : "ADC --";
    setPill(
      $("val-soil-badge"),
      online ? (sn.soil_state || (sn.soil_dry ? "DRY" : "MOIST")) : "--",
      online ? (sn.soil_dry ? "warn" : "ok") : ""
    );

    // Update Temp & Humidity SVG radial gauges
    const circ = 113.1;
    if ($("g-temp-arc")) {
      const tf = hasTemp ? Math.max(0, Math.min(1, Number(sn.temp_c) / 50.0)) : 0;
      $("g-temp-arc").setAttribute("stroke-dashoffset", String((circ * (1 - tf)).toFixed(1)));
    }
    if ($("g-hum-arc")) {
      const hf = (online && sn.dht_ok && sn.hum != null) ? Math.max(0, Math.min(1, Number(sn.hum) / 100.0)) : 0;
      $("g-hum-arc").setAttribute("stroke-dashoffset", String((circ * (1 - hf)).toFixed(1)));
    }

    // Record ONLY real live BLE packets received in this session
    if (online && Number(sn.seq ?? -1) !== lastSensorSeq) {
      lastSensorSeq = Number(sn.seq ?? 0);
      sensorTrend.push({
        t: hasTemp ? Number(sn.temp_c) : null,
        h: (sn.dht_ok && sn.hum != null) ? Number(sn.hum) : null,
        s: soilPct,
      });
      if (sensorTrend.length > 36) sensorTrend.shift();
      drawSensorChart();
    } else if (sensorTrend.length === 0) {
      drawSensorChart();
    }

    if (!sensorCfgDirty) {
      $("inp-soil-dry").value = sn.soil_dry_raw ?? 0;
      $("inp-soil-wet").value = sn.soil_wet_raw ?? 0;
      $("inp-soil-alert").value = sn.soil_alert_pct ?? 30;
      $("chk-ble-sensors").checked = sn.ble_sensors !== false;
    }
  }

  function drawSensorChart() {
    const cvs = $("sensor-chart");
    if (!cvs) return;
    const ctx = cvs.getContext("2d");
    const w = cvs.width;
    const h = cvs.height;
    ctx.fillStyle = "#080B0E";
    ctx.fillRect(0, 0, w, h);

    if (sensorTrend.length < 2) {
      ctx.fillStyle = "#84939F";
      ctx.font = "11px monospace";
      ctx.fillText(
        sensorTrend.length === 0 ? "Waiting for live ESP32 BLE telemetry packets..." : "1 packet received — awaiting next BLE frame...",
        12,
        h / 2 + 4
      );
      if ($("sensor-hist-meta")) $("sensor-hist-meta").textContent = `${sensorTrend.length} real samples`;
      return;
    }

    if ($("sensor-hist-meta")) $("sensor-hist-meta").textContent = `${sensorTrend.length} real BLE packets`;
    const drawSeries = (vals, maxVal, color) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      let started = false;
      vals.forEach((v, i) => {
        if (v == null) return;
        const x = (i / Math.max(1, vals.length - 1)) * (w - 16) + 8;
        const y = h - 8 - Math.max(0, Math.min(1, v / maxVal)) * (h - 16);
        if (!started) { ctx.moveTo(x, y); started = true; } else { ctx.lineTo(x, y); }
      });
      if (started) ctx.stroke();
    };
    drawSeries(sensorTrend.map((p) => p.t), 50, "#00D4FF");
    drawSeries(sensorTrend.map((p) => p.h), 100, "#A3E635");
    drawSeries(sensorTrend.map((p) => p.s), 100, "#FFB020");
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
    $("btn-llm-run").textContent = thinking ? "Thinking..." : tr("ask_llm");
    if (llm.updated_at || llm.error) {
      const latTxt = llm.latency_ms != null ? ` • ${llm.latency_ms}ms` : "";
      $("llm-meta").textContent = llm.error
        ? `${llm.updated_at || ""}${latTxt} • Note: ${llm.error}`
        : `Updated ${llm.updated_at}${latTxt}`;
    }
    if (!thinking && llm.reply) {
      $("llm-reply").textContent = llm.reply;
    }
    if (thinking && lastLlmStatus !== "THINKING") {
      speakMotherTongue(AI_THINKING_SPEECH[llm.lang || activeLang] || AI_THINKING_SPEECH.en, llm.lang || activeLang, false, AI_THINKING_SPEECH.en);
    } else if (!thinking && llm.reply && llm.updated_at && llm.updated_at !== lastSpokenLlmAt) {
      if (lastLlmStatus === "THINKING") {
        speakMotherTongue(llm.reply, llm.lang || activeLang, true, llm.speech_en || "");
      }
      lastSpokenLlmAt = llm.updated_at;
    }
    lastLlmStatus = st;
  }

  function renderNavMemory(mem, speedPct) {
    const cvs = $("nav-map");
    if (!cvs) return;
    const ctx = cvs.getContext("2d");
    const sz = Number(mem.grid_size || 25);
    const cellPx = cvs.width / sz;
    ctx.fillStyle = "#050a14";
    ctx.fillRect(0, 0, cvs.width, cvs.height);

    ctx.strokeStyle = "#0f1c30";
    ctx.lineWidth = 0.5;
    for (let i = 0; i <= sz; i += 5) {
      ctx.beginPath(); ctx.moveTo(i * cellPx, 0); ctx.lineTo(i * cellPx, cvs.height); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(0, i * cellPx); ctx.lineTo(cvs.width, i * cellPx); ctx.stroke();
    }

    (mem.visited || []).forEach(([gx, gy]) => {
      ctx.fillStyle = "rgba(56, 189, 248, 0.28)";
      ctx.fillRect(gx * cellPx, (sz - 1 - gy) * cellPx, cellPx, cellPx);
    });
    const hColors = {
      HEALTHY: "rgba(34, 197, 94, 0.85)",
      WATER_STRESS: "rgba(245, 158, 11, 0.88)",
      DISEASE_RISK: "rgba(239, 68, 68, 0.90)",
      HEAT_WARNING: "rgba(251, 146, 60, 0.85)",
    };
    (mem.health_cells || []).forEach((hc) => {
      ctx.fillStyle = hColors[hc.status] || "rgba(34, 197, 94, 0.7)";
      ctx.fillRect(Number(hc.x) * cellPx, (sz - 1 - Number(hc.y)) * cellPx, cellPx, cellPx);
    });
    (mem.blocked || []).forEach(([gx, gy]) => {
      ctx.fillStyle = "rgba(239, 68, 68, 0.72)";
      ctx.fillRect(gx * cellPx, (sz - 1 - gy) * cellPx, cellPx, cellPx);
    });

    const goal = mem.goal || {};
    if (goal.active) {
      const cx = (Number(goal.x) + 0.5) * cellPx;
      const cy = (sz - 0.5 - Number(goal.y)) * cellPx;
      ctx.strokeStyle = goal.reached ? "#22c55e" : "#f59e0b";
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(cx, cy, cellPx * 0.9, 0, Math.PI * 2); ctx.stroke();
    }

    const pose = mem.pose || { x: 12, y: 12, heading_deg: 0 };
    const rx = (Number(pose.x) + 0.5) * cellPx;
    const ry = (sz - 0.5 - Number(pose.y)) * cellPx;
    const rad = (Number(pose.heading_deg || 0) * Math.PI) / 180;
    ctx.fillStyle = "#22c55e";
    ctx.beginPath(); ctx.arc(rx, ry, Math.max(4, cellPx * 0.65), 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(rx, ry);
    ctx.lineTo(rx + Math.sin(rad) * cellPx * 1.4, ry - Math.cos(rad) * cellPx * 1.4);
    ctx.stroke();

    if ($("nav-mem-stats")) $("nav-mem-stats").textContent = `Visited: ${mem.visited_count ?? 1} • Blocked: ${mem.blocked_count ?? 0}`;
    if ($("nav-goal-stats")) {
      $("nav-goal-stats").textContent = goal.active
        ? `Goal: (${Number(goal.x).toFixed(0)},${Number(goal.y).toFixed(0)}) ${goal.reached ? "REACHED" : `${goal.dist ?? "--"}u`}`
        : "Goal: None";
    }
    if ($("nav-prog-ok")) {
      $("nav-prog-ok").textContent = `Motion: ${mem.progress_ok === false ? "STALL" : "OK"} • Speed: ${speedPct}%`;
    }
    const hcList = Array.isArray(mem.health_cells) ? mem.health_cells : [];
    const ws = mem.water_saved_pct != null ? `${mem.water_saved_pct}%` : "--%";
    if ($("nav-farm-meta")) {
      $("nav-farm-meta").textContent = `Farm Map: ${hcList.length} scans • Water Saved: ${ws}`;
    }
    if ($("val-water-saved")) {
      $("val-water-saved").textContent = ws;
    }
  }

  function renderPlant(pl) {
    if (!pl) return;
    const v = String(pl.verdict || "WAIT").toUpperCase();
    const plantName = pl.has_plant ? (pl.plant || "Crop") : "Standby";
    const conf = Number(pl.confidence || 0);
    const pillCls = v === "GOOD" ? "ok" : (v === "BAD" ? "bad" : (pl.ready ? "blue" : "warn"));

    setPill($("pill-plant"), pl.has_plant ? `${plantName.toUpperCase()}: ${v} (${conf}%)` : "CROP: STANDBY", pillCls);
    setPill($("plant-verdict-pill"), pl.has_plant ? `${v} • ${conf}%` : (pl.ready ? "READY (11 CROPS / 53 CLASSES)" : "LOADING ONNX..."), pillCls);

    $("plant-name").textContent = plantName;
    const pv = $("plant-verdict");
    pv.textContent = pl.verdict_label || tr(v.toLowerCase()) || v;
    pv.className = `plant-verdict ${v === "GOOD" ? "good" : (v === "BAD" ? "bad" : "wait")}`;
    $("plant-conf").textContent = pl.has_plant ? `${conf}%` : "--%";
    const msTxt = pl.scan_ms != null ? ` • ${pl.scan_ms}ms` : "";
    const sevTxt = (pl.has_plant && pl.severity_pct != null) ? ` • Severity: ${pl.severity_pct}% (${pl.severity_tier || "NONE"})` : "";
    $("plant-cond").textContent = `Condition: ${pl.condition || "--"}${sevTxt}${msTxt}`;
    $("plant-rec").textContent = pl.error || pl.recommendation || "";
    if ($("causal-label")) $("causal-label").textContent = pl.causal_label || "Standby";
    if ($("causal-action")) $("causal-action").textContent = pl.causal_action || "Scan a crop leaf for diagnosis";
    if ($("hero-causal-val")) {
      $("hero-causal-val").textContent = pl.has_plant
        ? `${pl.causal_label || pl.verdict}: ${pl.condition || ""} • ${pl.causal_action || ""}`
        : "Tap Check Crop Health to diagnose";
    }
    if (surdasMode && pl.has_plant) {
      const sig = `${pl.verdict}:${pl.plant}:${pl.condition}:${pl.causal_code}`;
      if (sig !== lastSurdasPlantSig) {
        lastSurdasPlantSig = sig;
        const msg = `${pl.plant || "Crop"} ${pl.condition || pl.verdict}. ${pl.causal_action || ""}`;
        speakMotherTongue(msg, activeLang, true, msg);
      }
    }
    if ($("causal-box")) {
      const cc = String(pl.causal_code || "");
      $("causal-box").className = `causal-box ${cc === "HEALTHY" ? "ok" : (cc === "DISEASE_RISK" ? "bad" : ((cc === "WATER_STRESS" || cc === "HEAT_WARNING") ? "warn" : ""))}`;
    }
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
          el.textContent = `[${item.time || ""}] ${item.plant || "Crop"}: ${item.verdict} (${item.confidence}%) — ${item.condition || ""}`;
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

  // Auto / Manual & Honest Confirmed E-STOP
  $("btn-mode").addEventListener("click", () => {
    const isAuto = !$("pill-mode").textContent.startsWith("MANUAL");
    apiPost("/api/nav/mode", { mode: isAuto ? "manual" : "autopilot" });
  });

  async function triggerEstop() {
    stopHoldDrive(false);
    const btn = $("btn-estop");
    btn.classList.remove("confirmed");
    btn.classList.add("pending");
    btn.textContent = "STOPPING...";
    const res = await apiPost("/api/car/command", { command: "stop" });
    btn.classList.remove("pending");
    if (res && (res.ok || res.command === "stop")) {
      btn.classList.add("confirmed");
      btn.textContent = "STOPPED ✓";
      setTimeout(() => {
        btn.classList.remove("confirmed");
        btn.textContent = tr("estop");
      }, 1200);
    } else {
      btn.textContent = "E-STOP ERR";
      setTimeout(() => {
        btn.textContent = tr("estop");
      }, 1500);
    }
  }
  $("btn-estop").addEventListener("click", triggerEstop);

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
  $("btn-leg-clear").addEventListener("click", () => {
    if (window.confirm("Clear all route waypoints?")) apiPost("/api/nav/route", { steps: [] });
  });

  if ($("nav-map")) {
    $("nav-map").addEventListener("click", (ev) => {
      const rect = $("nav-map").getBoundingClientRect();
      const gx = Math.max(0, Math.min(24, Math.floor(((ev.clientX - rect.left) / rect.width) * 25)));
      const gy = Math.max(0, Math.min(24, 24 - Math.floor(((ev.clientY - rect.top) / rect.height) * 25)));
      apiPost("/api/nav/goal", { x: gx, y: gy });
    });
  }
  if ($("btn-goal-clear")) $("btn-goal-clear").addEventListener("click", () => apiPost("/api/nav/goal", { clear: true }));
  if ($("btn-mem-reset")) {
    $("btn-mem-reset").addEventListener("click", () => {
      if (window.confirm("Reset Navigation Memory map?")) apiPost("/api/nav/memory/clear", {});
    });
  }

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
    if (ev.key === " ") {
      ev.preventDefault();
      triggerEstop();
      return;
    }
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
      const res = await apiPost("/api/llm/ask", q ? { question: q, lang: activeLang, async: true } : { lang: activeLang, async: true });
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
  document.querySelectorAll(".crop-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      const pk = btn.dataset.pack || "all";
      document.querySelectorAll(".crop-chip").forEach((b) => b.classList.toggle("active", b === btn));
      if ($("sel-plant-pack")) $("sel-plant-pack").value = pk;
      apiPost("/api/plant/config", { plant_pack: pk });
    });
  });
  $("btn-plant-clear").addEventListener("click", async () => {
    if (!window.confirm("Clear recent plant scan log?")) return;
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
      if (r.ok) {
        renderState(await r.json());
      } else if ($("conn-banner")) {
        $("conn-banner").classList.add("visible");
      }
    } catch (_e) {
      if ($("conn-banner")) $("conn-banner").classList.add("visible");
    }
  }
  poll();
  setInterval(poll, 800);
})();
