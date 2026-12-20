(function () {
  "use strict";
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];

  const HF = {
    $,
    $$,
    settings: null,
    system: null,
    pages: {},
    state: {},
    routes: {
      dashboard: ["Dashboard", "Everything local: write, check, paraphrase, detect and ship"],
      paraphrase: ["Paraphraser", "QuillBot-style modes with synonyms, strength and local streaming"],
      humanizer: ["Humanizer Lab", "GAN loop: 12B Q4 generator vs AI discriminator with meaning guard"],
      detector: ["AI Detector", "Overall AI probability with underlined spans and sentence scores"],
      grammar: ["Grammar Checker", "Spelling, agreement, punctuation and clarity — with one-click fixes"],
      summarizer: ["Summarizer", "Extractive summaries with keyword and sentence evidence"],
      writer: ["AI Writer", "Draft structured articles from a topic, tone and length"],
      plagiarism: ["Plagiarism Checker", "Five-gram overlap against supplied sources and your local history"],
      citation: ["Citation Generator", "APA, MLA, Chicago, IEEE and Vancouver formatting"],
      translator: ["Translator", "Local dictionary translation plus browser text-to-speech"],
      studio: ["Document Studio", "Canva-style canvas: extract PDF text boxes, set formatting aside, humanize each box, export"],
      history: ["History", "Every run stored locally in SQLite — search, restore, export"],
      models: ["Models & GPUs", "Dual-T4 allocation, downloads and engine readiness"],
      settings: ["Settings", "Hover any control for 3 seconds to read its explanation"],
      docs: ["Guide & Architecture", "How HumanForge works, runs locally and scales to Kaggle GPUs"],
    },
    esc(str) {
      return String(str ?? "")
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#039;");
    },
    words(text = "") {
      return (String(text).match(/[\w\u2019'-]+/g) || []).length;
    },
    pct(x, digits = 0) {
      const v = Number.isFinite(Number(x)) ? Number(x) : 0;
      return `${(v * 100).toFixed(digits)}%`;
    },
    clampPct(x) {
      return Math.max(0, Math.min(100, Number(x) || 0));
    },
    scoreColor(score) {
      const n = Number(score) || 0;
      if (n >= 0.7) return "var(--red)";
      if (n >= 0.4) return "var(--amber)";
      return "var(--green)";
    },
    ring(score, label, sub = "") {
      const p = HF.clampPct(Number(score) > 1 ? score : Number(score) * 100);
      const color = Number(score) > 1 && Number(score) > 70 ? "var(--red)" : HF.scoreColor(Number(score) > 1 ? Number(score) / 100 : score);
      const display = Number(score) > 1 ? `${Math.round(score)}` : `${Math.round(Number(score) * 100)}`;
      return `<div class="ring" style="--p:${p};--c:${color}" role="img" aria-label="${HF.esc(label)} ${display} percent"><div><strong>${display}</strong><span>${HF.esc(label)}${sub ? `<br>${HF.esc(sub)}` : ""}</span></div></div>`;
    },
    bar(score, color) {
      const n = Number(score) || 0;
      const pct = n <= 1 ? n * 100 : n;
      return `<div class="bar" role="progressbar" aria-valuenow="${Math.round(pct)}" aria-valuemin="0" aria-valuemax="100"><div style="width:${HF.clampPct(pct)}%;background:${color || HF.scoreColor(n <= 1 ? n : n / 100)}"></div></div>`;
    },
    async api(path, options = {}) {
      const res = await fetch(path, {
        headers: { "Content-Type": "application/json", ...(options.headers || {}) },
        ...options,
        body: options.body && typeof options.body !== "string" ? JSON.stringify(options.body) : options.body,
      });
      const text = await res.text();
      let data = {};
      try { data = text ? JSON.parse(text) : {}; } catch { data = { raw: text }; }
      if (!res.ok) {
        const detail = data.detail;
        const msg = typeof detail === "string" ? detail : detail?.message || `Request failed (${res.status})`;
        const err = new Error(msg);
        err.status = res.status;
        err.data = data;
        err.hint = detail?.hint || "";
        throw err;
      }
      return data;
    },
    toast(message, kind = "") {
      const el = document.createElement("div");
      el.className = `toast ${kind}`;
      el.innerHTML = HF.esc(message);
      $("#toastRoot").appendChild(el);
      setTimeout(() => el.remove(), 5200);
    },
    async copy(text, label = "Copied to clipboard") {
      try {
        await navigator.clipboard.writeText(text);
        HF.toast(label, "ok");
      } catch {
        const ta = document.createElement("textarea");
        ta.value = text;
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        ta.remove();
        HF.toast(label, "ok");
      }
    },
    download(filename, content, type = "text/plain") {
      const blob = content instanceof Blob ? content : new Blob([content], { type });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    },
    speak(text) {
      if (!("speechSynthesis" in window)) {
        HF.toast("Text-to-speech is not available in this browser.");
        return;
      }
      window.speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance(String(text).slice(0, 4000));
      u.rate = 0.98;
      window.speechSynthesis.speak(u);
    },
    async stream(path, body, onEvent) {
      const res = await fetch(path, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!res.ok || !res.body) {
        const data = await res.json().catch(() => ({}));
        throw new Error(data.detail?.message || data.detail || `Streaming failed (${res.status})`);
      }
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let last = null;
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() || "";
        for (const line of lines) {
          if (!line.startsWith("data:")) continue;
          const json = line.slice(5).trim();
          if (!json) continue;
          const event = JSON.parse(json);
          last = event;
          if (event.type === "error") throw new Error(event.message + (event.hint ? ` — ${event.hint}` : ""));
          onEvent?.(event);
        }
      }
      return last;
    },
    highlighted(text, spans = [], sentences = []) {
      const safe = HF.esc(text);
      if (!spans?.length && !sentences?.length) return safe;
      const marks = [];
      for (const sp of spans || []) marks.push({ start: sp.start, end: sp.end, score: sp.score, cls: sp.score >= 0.7 ? "ai-span" : "ai-span-low" });
      if (!marks.length) {
        for (const s of sentences || []) {
          if (s.score >= 0.55) marks.push({ start: s.start, end: s.end, score: s.score, cls: s.score >= 0.7 ? "ai-span" : "ai-span-low" });
        }
      }
      marks.sort((a, b) => a.start - b.start);
      let html = "";
      let pos = 0;
      const raw = String(text);
      for (const m of marks) {
        if (m.start < pos) continue;
        html += HF.esc(raw.slice(pos, m.start));
        html += `<span class="${m.cls}" title="${Math.round((m.score || 0) * 100)}% AI probability">${HF.esc(raw.slice(m.start, m.end))}</span>`;
        pos = m.end;
      }
      html += HF.esc(raw.slice(pos));
      return html || safe;
    },
    diffHighlight(original, output) {
      const orig = new Set(String(original).toLowerCase().match(/[\w\u2019'-]+/g) || []);
      const raw = String(output);
      let html = "";
      let last = 0;
      for (const m of raw.matchAll(/[\w\u2019'-]+/g)) {
        html += HF.esc(raw.slice(last, m.index));
        const word = m[0];
        html += orig.has(word.toLowerCase()) ? HF.esc(word) : `<mark class="changed">${HF.esc(word)}</mark>`;
        last = m.index + word.length;
      }
      html += HF.esc(raw.slice(last));
      return html;
    },
    emptyState(title, text, action = "") {
      return `<div class="card" style="text-align:center;padding:38px 22px"><div style="font-size:42px;color:var(--blue)">✦</div><h3>${HF.esc(title)}</h3><p class="muted">${HF.esc(text)}</p>${action}</div>`;
    },
    setLoading(btn, loading, label) {
      if (!btn) return;
      if (loading) {
        btn.dataset.old = btn.innerHTML;
        btn.disabled = true;
        btn.innerHTML = `<span aria-hidden="true">◌</span> ${HF.esc(label || "Working…")}`;
      } else {
        btn.disabled = false;
        if (btn.dataset.old) btn.innerHTML = btn.dataset.old;
      }
    },
    tipDelay() {
      const v = Number(HF.settings?.values?.["interface.tooltip_delay"]);
      return Number.isFinite(v) && v >= 250 ? v : 3000;
    },
    bindWordCounts(root = document) {
      $$("[data-words-for]", root).forEach((input) => {
        const target = document.getElementById(input.dataset.wordsFor);
        if (!target) return;
        const update = () => { target.textContent = `${HF.words(input.value)} words · ${input.value.length} chars`; };
        input.addEventListener("input", update);
        update();
      });
    },
    async loadSettings() {
      try {
        HF.settings = await HF.api("/api/settings");
        HF.applyPrefs(HF.settings.values || {});
      } catch {
        HF.settings = { values: {} };
      }
    },
    applyPrefs(values) {
      const root = document.documentElement;
      const theme = values["interface.theme"] || "dark";
      const resolved = theme === "system" ? (matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark") : theme;
      root.dataset.theme = resolved;
      root.dataset.density = values["interface.density"] || "comfortable";
      root.style.setProperty("--editor-font", `${values["interface.editor_font_size"] || 16}px`);
    },
  };

  window.HF = HF;
  window.$ = $;
  window.$$ = $$;

  // Delayed tooltips: pointer rests 3s by default (configurable), keyboard focus is faster.
  const tooltip = $("#tooltip");
  let tipTimer = null;
  let tipTarget = null;

  function tipContent(el) {
    const title = el.getAttribute("data-tip-title") || el.getAttribute("aria-label") || "";
    const body = el.getAttribute("data-tip") || "";
    const meta = el.getAttribute("data-tip-meta") || "";
    return `<strong>${HF.esc(title || "About this setting")}</strong>${HF.esc(body)}${meta ? `<div class="tip-meta">${HF.esc(meta)}</div>` : ""}`;
  }
  function showTip(el) {
    if (!el || el === document.body) return;
    tooltip.innerHTML = tipContent(el);
    tooltip.hidden = false;
    const r = el.getBoundingClientRect();
    const pad = 12;
    let left = Math.min(window.innerWidth - 380, Math.max(pad, r.left));
    let top = r.bottom + 10;
    if (top + 170 > window.innerHeight) top = Math.max(pad, r.top - 180);
    tooltip.style.left = `${left}px`;
    tooltip.style.top = `${top}px`;
    tipTarget = el;
  }
  function hideTip() {
    clearTimeout(tipTimer);
    tipTimer = null;
    tooltip.hidden = true;
    tipTarget = null;
  }
  function scheduleTip(el, delay) {
    clearTimeout(tipTimer);
    hideTip();
    tipTimer = setTimeout(() => showTip(el), delay);
  }
  document.addEventListener("mouseover", (e) => {
    const el = e.target.closest?.("[data-tip]");
    if (!el || el === tipTarget) return;
    scheduleTip(el, HF.tipDelay());
  });
  document.addEventListener("mouseout", (e) => {
    const el = e.target.closest?.("[data-tip]");
    if (el && !el.contains(e.relatedTarget)) hideTip();
  });
  document.addEventListener("focusin", (e) => {
    const el = e.target.closest?.("[data-tip]");
    if (el) scheduleTip(el, 450);
  });
  document.addEventListener("focusout", () => hideTip());
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") hideTip(); });
  window.addEventListener("scroll", hideTip, true);

  // Theme button
  $("#themeBtn")?.addEventListener("click", async () => {
    const current = document.documentElement.dataset.theme === "light" ? "dark" : "light";
    document.documentElement.dataset.theme = current;
    try {
      const values = await HF.api("/api/settings", { method: "PUT", body: { values: { "interface.theme": current } } });
      HF.settings.values = values.values;
    } catch {}
  });

  // Sidebar mobile
  $("#menuBtn")?.addEventListener("click", () => $("#sidebar").classList.toggle("open"));
  $$("#mainNav a").forEach((a) => a.addEventListener("click", () => $("#sidebar").classList.remove("open")));

  // Import document wizard
  const fileInput = $("#importFile");
  $("#importBtn")?.addEventListener("click", () => fileInput?.click());
  fileInput?.addEventListener("change", async () => {
    const file = fileInput.files?.[0];
    if (!file) return;
    const text = await file.text();
    window.dispatchEvent(new CustomEvent("hf:import", { detail: { text, name: file.name } }));
    HF.toast(`Imported ${file.name}. Paste target is ready.`, "ok");
    fileInput.value = "";
  });

  // Global search
  const searchInput = $("#globalSearch");
  const searchResults = $("#searchResults");
  const navItems = $$("#mainNav a").map((a) => ({ route: a.dataset.route, label: a.textContent.trim(), href: a.getAttribute("href") }));
  function renderSearch(q) {
    const query = q.trim().toLowerCase();
    if (!query) { searchResults.hidden = true; return; }
    const hits = navItems.filter((x) => x.label.toLowerCase().includes(query)).slice(0, 8);
    searchResults.innerHTML = hits.length
      ? hits.map((h) => `<a href="${h.href}"><span>${HF.esc(h.label)}</span><span class="pill pill-blue">tool</span></a>`).join("")
      : `<p class="muted" style="padding:10px">No matching tool. Try “grammar”, “citation” or “models”.</p>`;
    searchResults.hidden = false;
  }
  searchInput?.addEventListener("input", () => renderSearch(searchInput.value));
  searchInput?.addEventListener("focus", () => renderSearch(searchInput.value));
  document.addEventListener("click", (e) => {
    if (!e.target.closest(".topbar-actions")) searchResults.hidden = true;
  });

  // System pill refresh
  async function refreshSystem() {
    try {
      const [sys, health] = await Promise.all([HF.api("/api/system"), HF.api("/api/health")]);
      HF.system = sys;
      const mode = sys.engine_mode || health.engine_mode || "auto";
      const gpus = sys.gpus || [];
      const pill = $("#enginePill");
      const gpuPill = $("#gpuPill");
      if (pill) {
        pill.textContent = mode === "mock" ? "demo-local" : sys.cuda_available || gpus.length ? "neural-ready" : "auto · demo ready";
        pill.className = `pill ${mode === "mock" ? "pill-warn" : "pill-ok"}`;
      }
      if (gpuPill) {
        gpuPill.textContent = gpus.length ? `${gpus.length}× GPU · ${gpus[0].name}` : "CPU demo · no GPU";
        gpuPill.title = gpus.length ? gpus.map((g) => `GPU ${g.index}: ${g.memory_free_mb} MB free`).join("\n") : "No NVIDIA GPU detected. The local engine still runs fully.";
      }
      const side = $("#sideEngineText");
      if (side) {
        side.textContent = sys.readiness?.humanizer_downloaded
          ? "12B Q4 humanizer is downloaded. Neural mode will engage automatically; the demo engine remains as fallback."
          : "Local demo engine runs anywhere. Download the 12B Q4 models from Models & GPUs for neural mode.";
      }
    } catch {
      const pill = $("#enginePill");
      if (pill) { pill.textContent = "offline"; pill.className = "pill pill-bad"; }
    }
  }
  HF.refreshSystem = refreshSystem;

  // Setup wizard modal
  function openSetupWizard() {
    const root = $("#modalRoot");
    let step = 1;
    const steps = ["Engine", "Hardware", "Models", "Privacy"];
    function render() {
      let body = "";
      if (step === 1) {
        body = `<h3>How should HumanForge run?</h3><div class="choice-grid">
          <label class="choice"><input type="radio" name="wz-engine" value="auto" checked> <strong>Auto (recommended)</strong><p class="muted">Use the 12B Q4 models when downloaded; otherwise use the instant local demo engine.</p></label>
          <label class="choice"><input type="radio" name="wz-engine" value="mock"> <strong>Local demo only</strong><p class="muted">No downloads. Every tool still works with transparent local algorithms.</p></label>
          <label class="choice"><input type="radio" name="wz-engine" value="real"> <strong>Neural only</strong><p class="muted">Require real models and fail loudly if weights are missing.</p></label>
        </div>`;
      } else if (step === 2) {
        body = `<h3>Dual-T4 allocation</h3><div class="choice-grid">
          <label class="choice"><input type="radio" name="wz-gpu" value="dedicated" checked> <strong>One model per T4</strong><p class="muted">Humanizer on GPU 0, detector on GPU 1. Best throughput for the GAN loop.</p></label>
          <label class="choice"><input type="radio" name="wz-gpu" value="split"> <strong>Shard humanizer</strong><p class="muted">Split the 12B generator across both T4s for maximum context headroom.</p></label>
        </div><p class="muted">On a laptop with no GPU this is saved for later — nothing breaks.</p>`;
      } else if (step === 3) {
        body = `<h3>Download models on demand</h3><p class="muted">Weights are never committed to Git. Fetch them when you are ready, or keep the instant demo engine.</p><div class="code">./run.sh --download-models\n# humanizer  mistralai/Mistral-Nemo-Instruct-2407  ~24.5 GB download, ~7.6 GB VRAM in Q4\n# detector   desklib/ai-text-detector-v1.01        ~0.9 GB</div><label class="row" style="margin-top:12px"><input type="checkbox" id="wz-allow"> Allow in-app downloads from the Models page</label>`;
      } else {
        body = `<h3>Private by design</h3><p class="muted">Text, history and settings stay in <span class="kbd">data/</span> on this machine. There is no telemetry and no cloud account. Hover any setting for 3 seconds to see a plain-English explanation before you trust it.</p><p class="muted">Restart the server after changing checkpoint or GPU-allocation settings.</p>`;
      }
      root.innerHTML = `<div class="modal-backdrop" role="dialog" aria-modal="true" aria-label="Setup wizard"><div class="modal">
        <div class="space-between"><div><h2>HumanForge setup wizard</h2><p class="muted">Four steps. Everything is reversible in Settings.</p></div><button class="icon-btn" id="wzClose" type="button" aria-label="Close wizard">×</button></div>
        <div class="wizard-steps">${steps.map((s, i) => `<div class="wizard-step ${i + 1 === step ? "active" : ""}">${i + 1}. ${s}</div>`).join("")}</div>
        ${body}
        <div class="row" style="justify-content:space-between;margin-top:20px">
          <button class="btn btn-ghost" id="wzBack" type="button" ${step === 1 ? "disabled" : ""}>Back</button>
          <div class="row">${step < 4 ? `<button class="btn btn-primary" id="wzNext" type="button">Continue</button>` : `<button class="btn btn-primary" id="wzDone" type="button">Finish setup</button>`}</div>
        </div></div></div>`;
      $("#wzClose")?.addEventListener("click", close);
      const back = $("#wzBack"); if (back) back.onclick = () => { step--; render(); };
      const next = $("#wzNext"); if (next) next.onclick = () => { step++; render(); };
      const done = $("#wzDone"); if (done) done.onclick = async () => {
        try {
          await HF.api("/api/settings", { method: "PUT", body: { values: { "models.allow_download": !!$("#wz-allow")?.checked } } });
          localStorage.setItem("hf_setup_done", "1");
          HF.toast("Setup saved. Open Models & GPUs when you want the neural weights.", "ok");
          location.hash = "#/models";
        } catch (e) { HF.toast(e.message, "error"); }
        close();
      };
    }
    function close() { root.innerHTML = ""; }
    render();
  }
  HF.openSetupWizard = openSetupWizard;
  $("#openSetupBtn")?.addEventListener("click", openSetupWizard);

  document.addEventListener("DOMContentLoaded", async () => {
    await HF.loadSettings();
    await refreshSystem();
    if (!localStorage.getItem("hf_setup_done")) {
      // Gentle first-run nudge after the dashboard paints.
      setTimeout(() => { if (!localStorage.getItem("hf_setup_done")) openSetupWizard(); }, 600);
    }
  });
})();
