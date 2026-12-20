(function () {
  const { $, $$, HF } = window;
  HF.pages.humanizer = async (view) => {
    const vals = HF.settings?.values || {};
    const tone = vals["generation.tone"] || "natural";
    view.innerHTML = `
      <section class="card" style="border-color:rgba(217,164,65,.45)">
        <div class="card-head"><div><h2>Humanizer Lab — adversarial GAN loop</h2><p class="muted" style="margin:0">Generator (12B Q4) rewrites → discriminator scores &amp; underlines → meaning judge accepts or rejects. Every round is inspectable below.</p></div><span class="pill pill-blue">2× T4 READY</span></div>
        <div class="grid grid-3">
          <div class="field"><label for="hzModel" data-tip-title="Humanizer model" data-tip="Auto uses the configured 12B when available, otherwise the local fallback. 12B requires the downloaded neural checkpoint. Configured uses HUMANFORGE_HUMANIZER_URL. Bonsai uses the shared PrismML runtime.">Humanizer model</label>
            <select id="hzModel"><option value="auto">Auto (12B when ready)</option><option value="12b">12B Q4 humanizer</option><option value="configured">My configured endpoint</option><option value="bonsai">Bonsai 8B</option></select></div>
          <div class="field"><label for="hzTone" data-tip-title="Voice" data-tip="Overall voice for the rewrite. Natural preserves your register; Academic/Formal steer vocabulary and rhythm.">Voice</label>
            <select id="hzTone">${["natural", "casual", "professional", "academic", "storytelling", "journalistic"].map((t) => `<option value="${t}" ${t === tone ? "selected" : ""}>${t[0].toUpperCase() + t.slice(1)}</option>`).join("")}</select></div>
          <div class="field"><label for="hzStrength" data-tip-title="Rewrite strength" data-tip="How aggressively sentences are restructured. The meaning floor still protects facts, names and numbers.">Rewrite strength <span class="range-val" id="hzStrengthVal">${vals["generation.strength"] ?? 60}%</span></label>
            <input id="hzStrength" type="range" min="0" max="100" step="5" value="${vals["generation.strength"] ?? 60}"></div>
          <div class="field"><label for="hzRounds" data-tip-title="Maximum rounds" data-tip="Upper bound on generator/discriminator exchanges. Each round costs one rewrite plus one full detection pass.">Max rounds</label>
            <select id="hzRounds">${[1, 2, 3, 4, 5, 6].map((n) => `<option value="${n}" ${n === (vals["gan.max_rounds"] || 3) ? "selected" : ""}>${n} round${n > 1 ? "s" : ""}</option>`).join("")}</select></div>
          <div class="field"><label for="hzTarget" data-tip-title="Detector target" data-tip="Early-stop once AI probability is at or below this value AND meaning is above its floor.">Detector target <span class="range-val" id="hzTargetVal">${Math.round((vals["gan.detector_target"] ?? 0.12) * 100)}%</span></label>
            <input id="hzTarget" type="range" min="0" max="60" value="${Math.round((vals["gan.detector_target"] ?? 0.12) * 100)}"></div>
          <div class="field"><label for="hzFloor" data-tip-title="Meaning floor" data-tip="A candidate is rejected if meaning preservation drops below this — no matter how human it sounds. This is the anti-distortion guard.">Meaning floor <span class="range-val" id="hzFloorVal">${Math.round((vals["gan.meaning_floor"] ?? 0.72) * 100)}%</span></label>
            <input id="hzFloor" type="range" min="40" max="98" value="${Math.round((vals["gan.meaning_floor"] ?? 0.72) * 100)}"></div>
          <div class="field"><label for="hzTemp" data-tip-title="Temperature" data-tip="Sampling randomness for the neural rewriter. Lower is steadier; higher is more varied. Ignored by the demo engine.">Temperature <span class="range-val" id="hzTempVal">${vals["generation.temperature"] ?? 0.75}</span></label>
            <input id="hzTemp" type="range" min="0" max="1.5" step="0.05" value="${vals["generation.temperature"] ?? 0.75}"></div>
        </div>
        <div class="editor-shell" style="margin-top:6px">
          <div class="editor-pane"><div class="pane-head"><h3>Input document</h3><span class="word-count" id="hzInCount">0 words</span></div>
            <textarea id="hzIn" data-words-for="hzInCount" placeholder="Paste ultra-long text — essays, reports, chapters. It is chunked at sentence boundaries with context carried over."></textarea>
            <div class="row" style="margin-top:10px"><button class="btn btn-sm btn-ghost" id="hzSample" type="button">Load sample</button><button class="btn btn-sm btn-ghost" id="hzClear" type="button">Clear</button></div>
          </div>
          <div class="swap-col">⚔</div>
          <div class="editor-pane"><div class="pane-head"><h3>Best accepted output</h3><span class="word-count" id="hzOutCount">—</span></div>
            <div class="output-pane" id="hzOut"><span class="muted">The winning rewrite appears here with detector spans underlined. Rejected rounds never overwrite it.</span></div>
            <div class="row" style="margin-top:10px">
              <button class="btn btn-sm btn-ghost" id="hzCopy" type="button">Copy</button>
              <button class="btn btn-sm btn-ghost" id="hzDownload" type="button">Download .txt</button>
              <button class="btn btn-sm btn-ghost" id="hzSpeak" type="button">Listen</button>
            </div>
          </div>
        </div>
        <div class="row" style="margin-top:16px;justify-content:space-between;flex-wrap:wrap">
          <label class="row muted small"><input type="checkbox" id="hzSingle"> Single pass only (no adversarial search)</label>
          <div class="row"><span class="pill pill-warn" id="hzEnginePill">engine: …</span><button class="btn btn-violet" id="hzRun" type="button" style="padding:13px 24px">Run GAN loop ⚔</button></div>
        </div>
        <div id="hzLog" class="log" hidden style="margin-top:14px"></div>
      </section>
      <section id="hzResults" style="margin-top:var(--gap)"></section>
      <section class="card" style="margin-top:var(--gap)"><h3>Round-by-round evidence</h3><div id="hzTimeline" class="timeline"><p class="muted">Run the loop to see each generator proposal, detector score, meaning score, reward and accept/reject decision.</p></div></section>`;
    const input = $("#hzIn", view);
    const bindRange = (id, valId, suffix = "", scale = 1) => {
      const el = $(id, view);
      el?.addEventListener("input", () => { $(valId, view).textContent = scale === 100 ? `${el.value}${suffix}` : el.value + suffix; });
    };
    bindRange("#hzStrength", "#hzStrengthVal", "%");
    bindRange("#hzTarget", "#hzTargetVal", "%");
    bindRange("#hzFloor", "#hzFloorVal", "%");
    $("#hzTemp", view)?.addEventListener("input", (e) => $("#hzTempVal", view).textContent = e.target.value);
    HF.bindWordCounts(view);
    if (HF.state.handoffText) { input.value = HF.state.handoffText; input.dispatchEvent(new Event("input")); HF.state.handoffText = null; }
    let examples = [];
    try { examples = (await HF.api("/api/examples")).documents || []; } catch {}
    const sys = HF.system || {};
    $("#hzEnginePill", view).textContent = `mode: ${sys.engine_mode || "auto"} · humanizer: ${sys.readiness?.custom_humanizer ? "custom endpoint" : sys.readiness?.humanizer_downloaded ? "12B Q4" : "local demo"} · detector: ${sys.readiness?.detector_downloaded ? "classifier" : "local heuristics"}`;
    $("#hzSample", view)?.addEventListener("click", () => { input.value = examples[0]?.text || examples[1]?.text || ""; input.dispatchEvent(new Event("input")); });
    $("#hzClear", view)?.addEventListener("click", () => { input.value = ""; input.dispatchEvent(new Event("input")); });
    window.addEventListener("hf:import", (e) => { if (document.getElementById("hzIn")) { input.value = e.detail.text; input.dispatchEvent(new Event("input")); } });

    function renderTimeline(rounds, best) {
      const tl = $("#hzTimeline", view);
      if (!rounds?.length) return;
      tl.innerHTML = rounds.map((r) => `
        <div class="timeline-item">
          <div class="tl-dot ${r.accepted ? "ok" : "bad"}">${r.index}</div>
          <div class="card" style="padding:14px">
            <div class="space-between"><strong>Round ${r.index} — ${r.accepted ? "accepted" : "rejected"}</strong><span class="pill ${r.accepted ? "pill-ok" : "pill-bad"}">reward ${Number(r.reward).toFixed(3)}</span></div>
            <p class="muted small" style="margin:6px 0">${HF.esc(r.reason)}</p>
            <div class="grid grid-3" style="gap:10px">
              <div><div class="stat-label">Detector AI</div>${HF.bar(r.detector)}<strong>${HF.pct(r.detector)}</strong></div>
              <div><div class="stat-label">Meaning kept</div>${HF.bar(r.meaning, "var(--violet)")}<strong>${HF.pct(r.meaning)}</strong></div>
              <div><div class="stat-label">Time</div><strong>${r.elapsed_ms} ms</strong><div class="muted tiny">preview: ${HF.esc((r.preview || "").slice(0, 90))}…</div></div>
            </div>
          </div>
        </div>`).join("");
    }
    function renderResult(res) {
      const before = res.before, after = res.after, meaning = res.meaning;
      $("#hzOut", view).innerHTML = HF.highlighted(res.output, after.spans, after.sentences);
      $("#hzOutCount", view).textContent = `${HF.words(res.output)} words · ${res.elapsed_ms} ms · ${HF.esc(res.engine)}`;
      HF.state.lastGan = res.output;
      $("#hzResults", view).innerHTML = `
        <div class="grid grid-3">
          <div class="card"><div class="gauge-wrap">${HF.ring(before.overall, "BEFORE", "")}<div><div class="stat-label">Before</div><strong>${HF.pct(before.overall)} AI</strong><p class="muted small">${HF.esc(before.verdict)}<br>${HF.esc(before.engine)}</p></div></div></div>
          <div class="card"><div class="gauge-wrap">${HF.ring(after.overall, "AFTER", "")}<div><div class="stat-label">After</div><strong>${HF.pct(after.overall)} AI</strong><p class="muted small">${HF.esc(after.verdict)}<br>${HF.esc(after.engine)}</p></div></div></div>
          <div class="card"><div class="gauge-wrap">${HF.ring(meaning.score, "MEANING", "")}<div><div class="stat-label">Meaning preserved</div><strong>${HF.pct(meaning.score)} kept</strong><p class="muted small">Entity recall ${HF.pct(meaning.entity_recall)} · length ×${Number(meaning.length_ratio).toFixed(2)}${meaning.missing_entities?.length ? `<br><span style="color:var(--red)">Check: ${HF.esc(meaning.missing_entities.slice(0, 3).join(", "))}</span>` : ""}</p></div></div></div>
        </div>
        <div class="card" style="margin-top:var(--gap)"><div class="space-between"><h3 style="margin:0">Detector's view of the output</h3><span class="pill ${res.converged ? "pill-ok" : "pill-warn"}">${res.converged ? "converged ✓" : `${res.accepted_rounds} round(s) accepted`}</span></div><p class="muted small">Red underlines = likely AI spans in the final text. Overall: <strong>${HF.pct(after.overall)}</strong> across ${after.sentences?.length || 0} sentences.</p><div class="highlighted">${HF.highlighted(res.output, after.spans, after.sentences)}</div></div>`;
      renderTimeline(res.rounds, res.output);
    }
    $("#hzRun", view)?.addEventListener("click", async (ev) => {
      const text = input.value.trim();
      if (!text) { HF.toast("Paste or import a document first."); return; }
      const btn = ev.currentTarget;
      HF.setLoading(btn, true, "Fighting the discriminator…");
      const log = $("#hzLog", view);
      log.hidden = false; log.textContent = "";
      const payload = {
        text,
        model: $("#hzModel", view).value,
        options: {
          tone: $("#hzTone", view).value,
          strength: Number($("#hzStrength", view).value),
          readability: vals["generation.readability"] || "keep",
          preserve_entities: vals["generation.preserve_entities"] !== false,
          keep_structure: vals["generation.keep_structure"] !== false,
          temperature: Number($("#hzTemp", view).value),
          top_p: Number(vals["generation.top_p"] ?? 0.92),
          repetition_penalty: Number(vals["generation.repetition_penalty"] ?? 1.08),
          max_new_tokens: 0,
          seed: Number(vals["generation.seed"] ?? 7),
        },
        max_rounds: Number($("#hzRounds", view).value),
        detector_target: Number($("#hzTarget", view).value) / 100,
        meaning_floor: Number($("#hzFloor", view).value) / 100,
        patience: Number(vals["gan.patience"] ?? 1),
      };
      const single = $("#hzSingle", view).checked;
      try {
        if (single) {
          const res = await HF.api("/api/humanize", { method: "POST", body: { text, model: payload.model, options: payload.options } });
          renderResult(res);
          HF.toast("Single pass complete.", "ok");
        } else {
          const done = await HF.stream("/api/gan/stream", payload, (event) => {
            if (event.type === "start") log.textContent += `Engine: ${event.engine}\nBefore: ${HF.pct(event.before?.overall)} AI\n`;
            if (event.type === "phase") log.textContent += `${event.message}\n`;
            if (event.type === "round") {
              const r = event.round;
              log.textContent += `Round ${r.index}: detector ${HF.pct(r.detector)} · meaning ${HF.pct(r.meaning)} · ${r.accepted ? "ACCEPTED" : "rejected"}\n`;
              renderTimeline([...(HF.state._rounds || []), r].filter((x, i, a) => a.findIndex((y) => y.index === x.index) === i), null);
              HF.state._rounds = [...(HF.state._rounds || []), r];
            }
            if (event.type === "done" && event.result) renderResult(event.result);
          });
          HF.state._rounds = [];
          if (!done) throw new Error("No result streamed");
          HF.toast("GAN loop complete.", "ok");
        }
      } catch (e) {
        HF.toast(`${e.message}${e.hint ? ` — ${e.hint}` : ""}`.trim(), "error");
      } finally { HF.setLoading(btn, false); }
    });
    $("#hzCopy", view)?.addEventListener("click", () => HF.copy(HF.state.lastGan || $("#hzOut", view).innerText));
    $("#hzDownload", view)?.addEventListener("click", () => HF.download("humanized.txt", HF.state.lastGan || $("#hzOut", view).innerText));
    $("#hzSpeak", view)?.addEventListener("click", () => HF.speak(HF.state.lastGan || input.value));
  };
})();
