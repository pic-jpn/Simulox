const state = {
  config: null,
  hardware: null,
  catalog: [],
  installedModels: {},
  modelsRoot: "",
  running: false,
  activeBubbles: { 0: null, 1: null },
  liveCommitted: { 0: "", 1: "" },
  waveHistory: {
    partner: new Array(90).fill(0),
    self: new Array(90).fill(0)
  },
  waveEnergy: { partner: 0, self: 0 }
};

function post(type, extra = {}) {
  if (window.chrome && window.chrome.webview) {
    window.chrome.webview.postMessage({ type, ...extra });
  }
}

if (window.chrome && window.chrome.webview) {
  window.chrome.webview.addEventListener("message", (ev) => {
    const msg = ev.data;
    if (!msg || !msg.type) return;
    handleHostMessage(msg.type, msg.payload);
  });
}

function handleHostMessage(type, payload) {
  switch (type) {
    case "bootstrap":
      state.config = payload.config;
      state.hardware = payload.hardware;
      renderBootstrap(payload);
      break;
    case "audio_level":
      updateAudioLevel(payload.channelId, payload.rms);
      break;
    case "probe":
      updateProbePills(payload);
      break;
    case "asr_update":
      renderAsrPending(payload);
      break;
    case "translation":
      renderTranslation(payload);
      break;
    case "word_highlight":
      highlightWord(payload.seqId, payload.wordIndex);
      break;
    case "whiteboard":
      renderWhiteboard(payload);
      break;
    case "session_status":
      updateSessionStatus(payload);
      break;
    case "path_selected":
      if (payload.target && document.getElementById(payload.target)) {
        document.getElementById(payload.target).value = payload.path;
        saveConfig();
      }
      break;
    case "voice_profiles":
      renderVoiceProfiles(payload);
      break;
    case "download_progress":
      updateDownloadProgress(payload);
      break;
    case "model_applied":
      onModelApplied(payload);
      break;
    case "installed_models":
      state.installedModels = payload.installedModels || {};
      if (payload.modelsRoot) state.modelsRoot = payload.modelsRoot;
      renderCatalog(state.catalog, state.installedModels, state.modelsRoot);
      break;
    case "error":
      showErrorBanner(payload.title || "Error", payload.message || "An unknown error occurred.");
      break;
  }
}

function showErrorBanner(title, message) {
  document.getElementById("errorBannerTitle").textContent = title;
  document.getElementById("errorBannerMsg").textContent = message;
  document.getElementById("errorBanner").classList.remove("hidden");
}

function hideErrorBanner() {
  document.getElementById("errorBanner").classList.add("hidden");
}

function renderWhiteboard(wb) {
  const rev = document.getElementById("wbRev");
  const already = document.getElementById("wbAlready");
  const pending = document.getElementById("wbPending");
  if (!rev || !already || !pending) return;
  rev.textContent = `Ch${wb.seqId} · rev ${wb.revision}`;
  already.textContent = wb.alreadyTranslated || "-";
  pending.textContent = wb.untranslatedSource || "-";
}

function updateSessionStatus({ isRunning, message }) {
  state.running = isRunning;
  const btn = document.getElementById("startBtn");
  btn.textContent = isRunning ? "Stop" : "Start";
  btn.className = isRunning ? "btn btn-danger" : "btn btn-primary";
  document.getElementById("statusDot").classList.toggle("live", isRunning);
  document.getElementById("statusWrap").classList.toggle("connected", isRunning);
  document.getElementById("statusLabel").textContent = message || (isRunning ? "Live" : "Ready");
}

function renderVoiceProfiles(profiles) {
  const box = document.getElementById("voiceProfileList");
  if (!box) return;
  box.innerHTML = "";
  if (!profiles || profiles.length === 0) {
    box.innerHTML = `<div class="muted">No voice profiles registered yet (using built-in preset voice).</div>`;
    return;
  }
  for (const p of profiles) {
    const row = document.createElement("div");
    row.className = "catalog-item";
    row.innerHTML = `<span><strong>${p.name}</strong> <span class="muted">(${p.language})</span></span>`;
    const del = document.createElement("button");
    del.className = "btn btn-secondary btn-small";
    del.textContent = "Delete";
    del.onclick = () => post("delete_voice_profile", { id: p.id });
    row.appendChild(del);
    box.appendChild(row);
  }
}

/* ========================================================================= */
/* Real-time Waveform Renderer (DuplexKit Material 3 style)                  */
/* ========================================================================= */
function drawWaveform(canvasId, history, strokeColor, fillColor) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  const rect = canvas.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return;

  const dpr = window.devicePixelRatio || 1;
  const targetW = Math.round(rect.width * dpr);
  const targetH = Math.round(rect.height * dpr);
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }

  const ctx = canvas.getContext("2d");
  ctx.save();
  ctx.scale(dpr, dpr);
  const w = rect.width;
  const h = rect.height;
  const midY = h / 2;

  ctx.clearRect(0, 0, w, h);

  // Center baseline
  ctx.strokeStyle = "#e8eaed";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, midY);
  ctx.lineTo(w, midY);
  ctx.stroke();

  const barCount = history.length;
  const step = w / barCount;
  const barW = Math.max(2, step - 2);

  for (let i = 0; i < barCount; i++) {
    const amp = Math.min(1, history[i]);
    const barH = Math.max(2, amp * (h * 0.82));
    const x = i * step;
    const y = midY - barH / 2;

    ctx.fillStyle = amp > 0.04 ? strokeColor : "#dadce0";
    ctx.beginPath();
    ctx.roundRect(x, y, barW, barH, 2);
    ctx.fill();
  }
  ctx.restore();
}

function tickWaveforms() {
  // Smooth decay toward ambient noise floor when idle
  state.waveEnergy.partner *= 0.88;
  state.waveEnergy.self *= 0.88;

  const pVal = state.waveEnergy.partner > 0.02
    ? state.waveEnergy.partner * (0.65 + Math.random() * 0.55)
    : 0.015;
  const sVal = state.waveEnergy.self > 0.02
    ? state.waveEnergy.self * (0.65 + Math.random() * 0.55)
    : 0.015;

  state.waveHistory.partner.push(pVal);
  if (state.waveHistory.partner.length > 90) state.waveHistory.partner.shift();

  state.waveHistory.self.push(sVal);
  if (state.waveHistory.self.length > 90) state.waveHistory.self.shift();

  drawWaveform("partnerWaveCanvas", state.waveHistory.partner, "#1e8e3e", "#e6f4ea");
  drawWaveform("selfWaveCanvas", state.waveHistory.self, "#1a73e8", "#e8f0fe");

  document.getElementById("partnerRmsText").textContent = state.waveEnergy.partner.toFixed(3);
  document.getElementById("selfRmsText").textContent = state.waveEnergy.self.toFixed(3);

  const pActive = state.waveEnergy.partner > 0.04;
  const sActive = state.waveEnergy.self > 0.04;
  document.getElementById("partnerActiveDot").classList.toggle("active", pActive);
  document.getElementById("selfActiveDot").classList.toggle("active", sActive);
  document.getElementById("partnerStateTag").textContent = pActive ? "Speaking" : "Idle";
  document.getElementById("selfStateTag").textContent = sActive ? "Speaking" : "Idle";

  requestAnimationFrame(tickWaveforms);
}
requestAnimationFrame(tickWaveforms);

function updateAudioLevel(channelId, rms) {
  if (channelId === 1) state.waveEnergy.partner = Math.max(state.waveEnergy.partner, rms);
  else state.waveEnergy.self = Math.max(state.waveEnergy.self, rms);
}

/* ========================================================================= */
/* Bootstrap & Settings                                                      */
/* ========================================================================= */
function renderBootstrap({ config, hardware, languages, devices, catalog }) {
  document.getElementById("hwSummary").textContent =
    `${hardware.logicalCores}C · ${hardware.totalRamGb}GB · ${hardware.hasVulkanRuntime ? "Vulkan" : "CPU"}`;
  document.getElementById("hwBanner").textContent =
    `Fixed Stack: Nemotron 3.5 ASR 0.6B / Gemma 4 E4B / Qwen3-TTS 0.6B (JA / EN / ZH / KO) · ${hardware.logicalCores} Cores / ${hardware.totalRamGb}GB RAM / ${hardware.hasVulkanRuntime ? "Vulkan" : "CPU"}`;

  populateSelect("myLang", languages.map(l => ({ id: l.code, name: `${l.nativeName} (${l.code})` })), config.myLanguage);
  populateSelect("partnerLang", languages.map(l => ({ id: l.code, name: `${l.nativeName} (${l.code})` })), config.partnerLanguage);

  populateSelect("micSelect", devices.captureDevices.map(d => ({ id: d.id, name: d.friendlyName })), config.audio.micDeviceId);
  populateSelect("loopbackSelect", devices.renderDevices.map(d => ({ id: d.id, name: d.friendlyName })), config.audio.loopbackDeviceId);
  populateSelect("vmicSelect", devices.renderDevices.map(d => ({ id: d.id, name: d.friendlyName })), config.audio.virtualMicOutputDeviceId);
  populateSelect("headphoneSelect", devices.renderDevices.map(d => ({ id: d.id, name: d.friendlyName })), config.audio.headphoneOutputDeviceId);

  document.getElementById("duckingSlider").value = config.audio.originalAudioDuckingPercent;
  document.getElementById("duckingVal").textContent = `${config.audio.originalAudioDuckingPercent}%`;
  document.getElementById("aecToggle").checked = config.audio.enableWebRtcAec3;
  document.getElementById("noiseGateToggle").checked = config.audio.enableNoiseGate !== false;
  document.getElementById("muteFallbackToggle").checked = config.audio.muteMicDuringTtsFallback;
  document.getElementById("llmPath").value = config.models.llmModelPath || "";
  document.getElementById("asrPath").value = config.models.asrModelDir || "";
  document.getElementById("llmThreads").value = config.threads.llmThreads;
  document.getElementById("asrThreads").value = config.threads.asrThreads;
  document.getElementById("ttsThreads").value = config.threads.ttsThreads;
  document.getElementById("nCtx").value = config.contextSize;

  state.catalog = catalog;
  state.installedModels = arguments[0].installedModels || {};
  state.modelsRoot = arguments[0].modelsRoot || "";
  updateThreadSummary();
  renderCatalog(state.catalog, state.installedModels, state.modelsRoot);
  renderGlossary();
  renderVoiceProfiles(arguments[0].voiceProfiles || []);
  applyRoutingUi(config.routingMode);
}

function populateSelect(id, items, selected) {
  const el = document.getElementById(id);
  el.innerHTML = "";
  for (const item of items) {
    const opt = document.createElement("option");
    opt.value = item.id;
    opt.textContent = item.name;
    if (item.id === selected) opt.selected = true;
    el.appendChild(opt);
  }
}

function isCatalogModelActive(m, installedPath) {
  const cfg = state.config?.models;
  if (!cfg || !installedPath) return false;

  const norm = (p) => (p || "").replace(/\//g, "\\").toLowerCase().trim();
  if (m.kind === "llm") return norm(cfg.llmModelPath) === norm(installedPath);
  if (m.kind === "asr") return norm(cfg.asrModelDir) === norm(installedPath);
  if (m.kind === "tts") return m.id === "qwen3-tts-0.6b" && cfg.ttsBackend === "qwen3Tts";
  return false;
}

function renderCatalog(catalog, installedModels = {}, modelsRoot = "") {
  const box = document.getElementById("catalogList");
  box.innerHTML = "";
  if (modelsRoot) {
    const dirNote = document.createElement("div");
    dirNote.className = "muted mono";
    dirNote.style.fontSize = "11px";
    dirNote.textContent = `Models folder: ${modelsRoot}`;
    box.appendChild(dirNote);
  }

  const sections = [
    { kind: "asr", title: "ASR · Speech Recognition", badge: "ASR", badgeCls: "role-asr" },
    { kind: "llm", title: "LLM · Simultaneous Translator (Text KV)", badge: "LLM", badgeCls: "role-llm" },
    { kind: "tts", title: "TTS · Streaming Speech Synthesis", badge: "TTS", badgeCls: "role-tts" }
  ];

  for (const sec of sections) {
    const group = catalog.filter(m => m.kind === sec.kind);
    if (group.length === 0) continue;

    const head = document.createElement("div");
    head.className = "catalog-sec-head";
    head.innerHTML = `<span class="role-badge ${sec.badgeCls}">${sec.badge}</span><span>${sec.title}</span>`;
    box.appendChild(head);

    for (const m of group) {
      const installedPath = installedModels[m.id] || "";
      const isBuiltIn = m.id === "windows-builtin-tts";
      const isActive = isCatalogModelActive(m, installedPath);
      const row = document.createElement("div");
      row.className = "catalog-item";
      row.style.flexDirection = "column";
      row.style.alignItems = "stretch";
      row.dataset.modelId = m.id;

      let actionHtml;
      if (m.externalPageOnly) {
        actionHtml =
          `<a class="btn btn-secondary btn-small" href="${m.repoUrl}" target="_blank" style="text-decoration:none;">HF Page</a>` +
          (isActive
            ? `<button class="btn btn-selected btn-small" type="button" disabled>Active</button>`
            : `<button class="btn btn-outline btn-small builtin-btn" data-backend="neuTtsMini" type="button">Use</button>`);
      } else if (isActive) {
        actionHtml = `<button class="btn btn-selected btn-small" type="button" disabled>Active</button>`;
      } else if (isBuiltIn) {
        actionHtml = `<button class="btn btn-outline btn-small builtin-btn" data-backend="${m.id === "qwen3-tts-0.6b" ? "qwen3Tts" : "windowsBuiltIn"}" type="button">Use</button>`;
      } else if (installedPath) {
        actionHtml = `<button class="btn btn-outline btn-small dl-btn" type="button">Use</button>`;
      } else {
        actionHtml = `<button class="btn btn-primary btn-small dl-btn" type="button">Download</button>`;
      }

      row.innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;">
          <div style="min-width:0;">
            <div style="font-weight:600;font-size:13px;display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
              <span class="role-badge ${sec.badgeCls}">${sec.badge}</span>
              <span>${m.name}</span>
              <span class="mono" style="color:var(--text-muted);font-size:11px;">(${m.sizeLabel})</span>
            </div>
            <div style="font-size:11px;color:var(--text-secondary);margin-top:2px;">${m.description}</div>
          </div>
          <div style="display:flex;gap:6px;flex-shrink:0;">${actionHtml}</div>
        </div>
        <div class="dl-progress-wrap hidden">
          <div class="dl-bar-bg"><div class="dl-bar-fill"></div></div>
          <div class="dl-status-row mono"><span class="dl-status-text">0%</span><button class="btn btn-secondary btn-small dl-cancel-btn" type="button" style="padding:2px 8px;font-size:11px;">Cancel</button></div>
        </div>`;

      const builtInBtn = row.querySelector(".builtin-btn");
      if (builtInBtn) {
        builtInBtn.onclick = () => {
          saveConfig();
          renderCatalog(state.catalog, state.installedModels, state.modelsRoot);
        };
      }

      const dlBtn = row.querySelector(".dl-btn");
      if (dlBtn) {
        dlBtn.onclick = () => {
          if (installedPath) {
            applyPathToInput(m.kind, installedPath, m.id);
            renderCatalog(state.catalog, state.installedModels, state.modelsRoot);
            return;
          }
          dlBtn.disabled = true;
          dlBtn.textContent = "Downloading...";
          row.querySelector(".dl-progress-wrap").classList.remove("hidden");
          post("download_model", { modelId: m.id });
        };
      }
      row.querySelector(".dl-cancel-btn").onclick = () => post("cancel_download", { modelId: m.id });
      box.appendChild(row);
    }

    // Render user-registered custom models under the same role section
    const customList = (state.config?.customModels || []).filter(c => c.kind === sec.kind);
    for (const cm of customList) {
      const activePath = cm.kind === "llm" ? state.config.models.llmModelPath
        : cm.kind === "asr" ? state.config.models.asrModelDir
        : state.config.models.neuTtsModelPath;
      const isCustomActive = (activePath || "").toLowerCase() === (cm.path || "").toLowerCase();
      const cRow = document.createElement("div");
      cRow.className = "catalog-item";
      cRow.innerHTML = `
        <div style="min-width:0;">
          <div style="font-weight:600;font-size:13px;display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
            <span class="role-badge ${sec.badgeCls}">${sec.badge}</span>
            <span>${cm.name}</span>
            <span class="brand-tag">Custom</span>
          </div>
          <div class="mono" style="font-size:11px;color:var(--text-secondary);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${cm.path}</div>
        </div>
        <div style="display:flex;gap:6px;flex-shrink:0;">
          ${isCustomActive
            ? `<button class="btn btn-selected btn-small" type="button" disabled>Active</button>`
            : `<button class="btn btn-outline btn-small use-custom-btn" type="button">Use</button>`}
          <button class="btn btn-secondary btn-small del-custom-btn" type="button">Delete</button>
        </div>`;
      const useBtn = cRow.querySelector(".use-custom-btn");
      if (useBtn) {
        useBtn.onclick = () => {
          applyPathToInput(cm.kind, cm.path, cm.id);
          renderCatalog(state.catalog, state.installedModels, state.modelsRoot);
        };
      }
      cRow.querySelector(".del-custom-btn").onclick = () => {
        state.config.customModels = state.config.customModels.filter(x => x.id !== cm.id);
        saveConfig();
        renderCatalog(state.catalog, state.installedModels, state.modelsRoot);
      };
      box.appendChild(cRow);
    }
  }
}

function updateDownloadProgress(p) {
  const row = document.querySelector(`.catalog-item[data-model-id="${p.modelId}"]`);
  if (!row) return;
  const wrap = row.querySelector(".dl-progress-wrap");
  const fill = row.querySelector(".dl-bar-fill");
  const text = row.querySelector(".dl-status-text");
  const btn = row.querySelector(".dl-btn");

  if (p.status === "completed") {
    fill.style.width = "100%";
    text.textContent = "Completed! Applied automatically";
    btn.disabled = false;
    btn.className = "btn btn-outline btn-small dl-btn";
    btn.textContent = "Applied";
    setTimeout(() => wrap.classList.add("hidden"), 2500);
    return;
  }
  if (p.status === "cancelled" || p.status === "error") {
    wrap.classList.add("hidden");
    btn.disabled = false;
    btn.textContent = "Download";
    if (p.status === "error" && p.error) alert(`Download failed: ${p.error}`);
    return;
  }

  wrap.classList.remove("hidden");
  fill.style.width = `${p.percent.toFixed(1)}%`;
  const mb = p.bytesDownloaded ? `${(p.bytesDownloaded / 1048576).toFixed(1)} MB` : "";
  const tot = p.totalBytes ? ` / ${(p.totalBytes / 1048576).toFixed(1)} MB` : "";
  const spd = p.speedMbPerSec > 0 ? ` · ${p.speedMbPerSec.toFixed(1)} MB/s` : "";
  text.textContent = p.bytesDownloaded > 0 ? `${p.percent.toFixed(1)}% (${mb}${tot}${spd})` : p.status;
}

function onModelApplied({ modelId, kind, path, config }) {
  state.config = config;
  state.installedModels[modelId] = path;
  applyPathToInput(kind, path, modelId);
  renderCatalog(state.catalog, state.installedModels, state.modelsRoot);
}

function applyPathToInput(kind, path) {
  if (kind === "llm") document.getElementById("llmPath").value = path;
  else if (kind === "asr") document.getElementById("asrPath").value = path;
  saveConfig();
}

function renderGlossary() {
  const box = document.getElementById("glossaryList");
  box.innerHTML = "";
  const list = state.config?.glossary || [];
  list.forEach((g, idx) => {
    const row = document.createElement("div");
    row.className = "catalog-item";
    row.innerHTML = `<span><strong>${g.source}</strong> → ${g.target}</span>`;
    const del = document.createElement("button");
    del.className = "btn btn-secondary btn-small";
    del.textContent = "Delete";
    del.onclick = () => { list.splice(idx, 1); renderGlossary(); };
    row.appendChild(del);
    box.appendChild(row);
  });
}

/* ========================================================================= */
/* Probe & LINE-style Chat Rendering                                         */
/* ========================================================================= */
function updateProbePills({ decision }) {
  document.getElementById("pillWait").className = "pill" + (decision === "wait" ? " wait-on" : "");
  document.getElementById("pillCommit").className = "pill" + (decision === "commit" ? " commit-on" : "");
  document.getElementById("pillFinal").className = "pill" + (decision === "final" ? " final-on" : "");
}

function getActiveChatFeed() {
  const is1ch = state.config?.routingMode === "faceToFace1Ch";
  const emptyId = is1ch ? "chatEmpty1ch" : "chatEmpty2ch";
  const emptyEl = document.getElementById(emptyId);
  if (emptyEl) emptyEl.classList.add("hidden");
  return document.getElementById(is1ch ? "chatFeed1ch" : "chatFeed2ch");
}

function ensureChatBubble(channelId) {
  let row = state.activeBubbles[channelId];
  if (row) return row;

  const feed = getActiveChatFeed();
  const isPartner = channelId === 1;
  row = document.createElement("div");
  row.className = `chat-row ${isPartner ? "partner" : "self"}`;
  row.innerHTML = `
    <div class="chat-avatar">${isPartner ? "P" : "You"}</div>
    <div class="chat-bubble">
      <div class="bubble-src"></div>
      <div class="bubble-tgt"></div>
      <div class="bubble-meta mono"></div>
    </div>`;
  feed.appendChild(row);
  state.activeBubbles[channelId] = row;
  return row;
}

function renderAsrPending({ channelId, committed, pending }) {
  if (committed) {
    state.liveCommitted[channelId] = (state.liveCommitted[channelId] || "") + committed;
  }
  const fullCommitted = state.liveCommitted[channelId] || "";

  const capEl = document.getElementById(channelId === 1 ? "partnerLiveCaption" : "selfLiveCaption");
  if (capEl) {
    capEl.innerHTML = `${escapeHtml(fullCommitted)} <span class="pending">${escapeHtml(pending || "")}</span>`;
  }

  const row = ensureChatBubble(channelId);
  row.dataset.committedSrc = (row.dataset.committedSrc || "") + (committed || "");
  row.querySelector(".bubble-src").innerHTML =
    `${escapeHtml(row.dataset.committedSrc)} <span class="bubble-pending">${escapeHtml(pending || "")}</span>`;

  const feed = getActiveChatFeed();
  feed.scrollTop = feed.scrollHeight;
}

function escapeHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function renderTranslation({ seqId, decision, source, text, timings, probeMs, genMs }) {
  const row = ensureChatBubble(seqId);

  // Preserve full accumulated source text across multiple [C] commits
  const prevSrc = row.dataset.committedSrc || "";
  if (!prevSrc && source) {
    row.dataset.committedSrc = source;
  } else if (source && !prevSrc.includes(source)) {
    row.dataset.committedSrc = prevSrc + source;
  }
  row.querySelector(".bubble-src").textContent = row.dataset.committedSrc || source || "";

  // Append incremental translated words (never overwrite prior [C] chunks in the same bubble)
  const tgtEl = row.querySelector(".bubble-tgt");
  const baseIdx = tgtEl.querySelectorAll(".word-span").length;
  const words = timings && timings.length > 0 ? timings.map(t => t.word) : text.split(" ");
  words.forEach((w, idx) => {
    const sp = document.createElement("span");
    sp.className = "word-span";
    sp.dataset.chunkIdx = idx;
    sp.dataset.idx = baseIdx + idx;
    sp.textContent = w + (words.length > 1 ? " " : "");
    tgtEl.appendChild(sp);
  });
  row.dataset.lastChunkOffset = String(baseIdx);

  const tag = decision === "final" ? "[F] Final" : "[C] Commit";
  const nowStr = new Date().toLocaleTimeString("en-US", { hour12: false, hour: "2-digit", minute: "2-digit", second: "2-digit" });
  row.querySelector(".bubble-meta").innerHTML =
    `<span>${tag} · ${(probeMs + genMs).toFixed(0)}ms</span><span>${nowStr}</span>`;

  document.getElementById("statProbeMs").textContent = probeMs.toFixed(1);
  document.getElementById("statGenMs").textContent = genMs.toFixed(1);

  if (decision === "final") {
    state.activeBubbles[seqId] = null;
    state.liveCommitted[seqId] = "";
  }
  const feed = getActiveChatFeed();
  feed.scrollTop = feed.scrollHeight;
}

function highlightWord(seqId, wordIndex) {
  const feed = getActiveChatFeed();
  const isPartner = seqId === 1;
  const rows = feed.querySelectorAll(isPartner ? ".chat-row.partner" : ".chat-row.self");
  const lastRow = rows[rows.length - 1];
  if (!lastRow) return;
  const offset = Number(lastRow.dataset.lastChunkOffset || 0);
  lastRow.querySelectorAll(".word-span").forEach((sp) => {
    sp.classList.toggle("active", Number(sp.dataset.idx) === offset + wordIndex);
  });
}

function clearChats() {
  state.activeBubbles = { 0: null, 1: null };
  for (const [feedId, emptyId] of [["chatFeed2ch", "chatEmpty2ch"], ["chatFeed1ch", "chatEmpty1ch"]]) {
    const feed = document.getElementById(feedId);
    feed.querySelectorAll(".chat-row").forEach(n => n.remove());
    const em = document.getElementById(emptyId);
    if (em) em.classList.remove("hidden");
  }
}

function applyRoutingUi(mode) {
  document.querySelectorAll("#routingToggle button").forEach(b => b.classList.toggle("active", b.dataset.val === mode));
  const is1ch = mode === "faceToFace1Ch";
  document.getElementById("workspace2ch").classList.toggle("hidden", is1ch);
  document.getElementById("workspace1ch").classList.toggle("hidden", !is1ch);
}

function updateThreadSummary() {
  if (!state.config) return;
  const t = state.config.threads;
  document.getElementById("threadSummary").textContent =
    `Threads: LLM ${t.llmThreads} / ASR ${t.asrThreads} / TTS ${t.ttsThreads} · KV ${state.config.kvCacheType}`;
}

function saveConfig() {
  if (!state.config) return;
  state.config.myLanguage = document.getElementById("myLang").value;
  state.config.partnerLanguage = document.getElementById("partnerLang").value;
  if (state.config.partnerLanguage === state.config.myLanguage) {
    state.config.partnerLanguage = state.config.myLanguage === "en" ? "ja" : "en";
    document.getElementById("partnerLang").value = state.config.partnerLanguage;
  }
  state.config.audio.micDeviceId = document.getElementById("micSelect").value;
  state.config.audio.loopbackDeviceId = document.getElementById("loopbackSelect").value;
  state.config.audio.virtualMicOutputDeviceId = document.getElementById("vmicSelect").value;
  state.config.audio.headphoneOutputDeviceId = document.getElementById("headphoneSelect").value;
  state.config.audio.originalAudioDuckingPercent = Number(document.getElementById("duckingSlider").value);
  state.config.audio.enableWebRtcAec3 = document.getElementById("aecToggle").checked;
  state.config.audio.enableNoiseGate = document.getElementById("noiseGateToggle").checked;
  state.config.audio.muteMicDuringTtsFallback = document.getElementById("muteFallbackToggle").checked;
  state.config.models.asrBackend = "nemotronStreaming";
  state.config.models.ttsBackend = "qwen3Tts";
  state.config.models.llmModelPath = document.getElementById("llmPath").value.trim();
  state.config.models.asrModelDir = document.getElementById("asrPath").value.trim();
  state.config.threads.llmThreads = Number(document.getElementById("llmThreads").value);
  state.config.threads.asrThreads = Number(document.getElementById("asrThreads").value);
  state.config.threads.ttsThreads = Number(document.getElementById("ttsThreads").value);
  state.config.contextSize = Number(document.getElementById("nCtx").value);
  updateThreadSummary();
  post("update_config", { config: state.config });
}

// Event wiring
document.querySelectorAll("#routingToggle button").forEach(btn => {
  btn.onclick = () => {
    if (!state.config) return;
    state.config.routingMode = btn.dataset.val;
    applyRoutingUi(btn.dataset.val);
    saveConfig();
  };
});

document.getElementById("duckingSlider").oninput = (e) => {
  const val = Number(e.target.value);
  document.getElementById("duckingVal").textContent = `${val}%`;
  post("set_ducking", { percent: val });
};

document.getElementById("startBtn").onclick = () => {
  hideErrorBanner();
  saveConfig();
  post(state.running ? "stop_session" : "start_session");
};

document.getElementById("dismissErrorBtn").onclick = hideErrorBanner;

document.querySelectorAll("[data-browse]").forEach(btn => {
  btn.onclick = () => post("browse_path", { target: btn.dataset.browse });
});

document.getElementById("myLang").onchange = () => {
  const my = document.getElementById("myLang").value;
  const partnerEl = document.getElementById("partnerLang");
  if (partnerEl.value === my) {
    partnerEl.value = my === "en" ? "ja" : "en";
  }
  saveConfig();
};

document.getElementById("partnerLang").onchange = () => {
  const partner = document.getElementById("partnerLang").value;
  const myEl = document.getElementById("myLang");
  if (myEl.value === partner) {
    myEl.value = partner === "en" ? "ja" : "en";
  }
  saveConfig();
};

document.getElementById("registerVoiceWavBtn").onclick = () => {
  const name = document.getElementById("voiceNameInput").value.trim() || "Custom Voice";
  post("register_voice_wav", { name, language: state.config?.myLanguage || "ja" });
};

document.getElementById("demoBtn").onclick = () => post("demo_simulate");
document.getElementById("clearChatBtn").onclick = clearChats;
document.getElementById("clearChat1chBtn").onclick = clearChats;
document.getElementById("settingsBtn").onclick = () => {
  document.getElementById("drawerBackdrop").classList.remove("hidden");
  post("refresh_models");
};
document.getElementById("closeDrawerBtn").onclick = () => document.getElementById("drawerBackdrop").classList.add("hidden");
document.getElementById("saveSettingsBtn").onclick = () => { saveConfig(); document.getElementById("drawerBackdrop").classList.add("hidden"); };

document.getElementById("addGlossBtn").onclick = () => {
  const src = document.getElementById("glossSrc").value.trim();
  const tgt = document.getElementById("glossTgt").value.trim();
  if (!src || !tgt || !state.config) return;
  state.config.glossary.push({ source: src, target: tgt, note: "" });
  document.getElementById("glossSrc").value = "";
  document.getElementById("glossTgt").value = "";
  renderGlossary();
};

document.querySelectorAll("#drawerTabs button").forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll("#drawerTabs button").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    document.querySelectorAll(".tab-panel").forEach(p => p.classList.add("hidden"));
    document.getElementById(`tab-${btn.dataset.tab}`).classList.remove("hidden");
    if (btn.dataset.tab === "models") post("refresh_models");
  };
});

post("init");
