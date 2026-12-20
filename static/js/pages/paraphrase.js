(function () {
  const { $, $$, HF } = window;
  const fallbackModes = {
    standard: ["Standard", "Balanced paraphrases"], fluency: ["Fluency", "Smooth flow"], formal: ["Formal", "Professional tone"],
    simple: ["Simple", "Plain words"], creative: ["Creative", "Bold restructuring"], expand: ["Expand", "Add connecting detail"], shorten: ["Shorten", "Compress"],
  };
  HF.pages.paraphrase = async (view) => {
    let modes = fallbackModes;
    try {
      const data = await HF.api("/api/modes");
      modes = Object.fromEntries(Object.entries(data.modes || {}).map(([k, v]) => [k, [v.label, v.desc]]));
    } catch {}
    let examples = [];
    try { examples = (await HF.api("/api/examples")).documents || []; } catch {}
    view.innerHTML = `
      <section class="card">
        <div class="card-head"><div><h2>Paraphraser</h2><p class="muted" style="margin:0">Paste or import text, pick a mode, set synonym strength. Output streams back chunk by chunk.</p></div><span class="pill pill-ok" id="paraEngine">local engine</span></div>
        <div class="mode-pills" role="tablist" aria-label="Paraphrase modes">
          ${Object.entries(modes).map(([key, [label, desc]], i) => `<button type="button" role="tab" aria-selected="${i === 0 ? "true" : "false"}" class="mode-pill ${i === 0 ? "active" : ""}" data-mode="${key}" data-tip-title="${HF.esc(label)} mode" data-tip="${HF.esc(desc)}">${label}<small>${HF.esc(desc)}</small></button>`).join("")}
        </div>
        <div class="editor-shell">
          <div class="editor-pane">
            <div class="pane-head"><h3>Original</h3><span class="word-count" id="paraInCount">0 words</span></div>
            <textarea id="paraIn" data-words-for="paraInCount" placeholder="Paste your paragraph, essay section or whole document here…" aria-label="Original text"></textarea>
            <div class="row" style="margin-top:12px">
              <button class="btn btn-ghost btn-sm" id="paraSample" type="button">Load sample</button>
              <button class="btn btn-ghost btn-sm" id="paraClear" type="button">Clear</button>
              <label class="muted small" data-tip-title="Synonym strength" data-tip="Controls how many words are swapped for synonyms in this mode. The Humanizer Lab uses a separate rewrite-strength control with a meaning guard.">Strength
                <input id="paraStrength" type="range" min="0" max="100" value="60" style="width:130px;vertical-align:middle">
              </label><span class="range-val" id="paraStrengthVal" style="min-width:52px">60</span>
            </div>
          </div>
          <div class="swap-col" aria-hidden="true">⇄</div>
          <div class="editor-pane">
            <div class="pane-head"><h3>Paraphrased</h3><div class="row"><span class="word-count" id="paraOutCount">—</span><span class="pill pill-blue" id="paraChanged" hidden>0% changed</span></div></div>
            <div class="output-pane" id="paraOut" aria-live="polite"><span class="muted">Your paraphrase will appear here. Changed words are highlighted with the accent color.</span></div>
            <div class="row" style="margin-top:12px">
              <button class="btn btn-ghost btn-sm" id="paraCopy" type="button">Copy</button>
              <button class="btn btn-ghost btn-sm" id="paraDownload" type="button">Download .txt</button>
              <button class="btn btn-ghost btn-sm" id="paraToDetector" type="button">Send to Detector</button>
              <button class="btn btn-ghost btn-sm" id="paraToHumanizer" type="button">Send to Humanizer Lab</button>
            </div>
          </div>
        </div>
        <div class="row" style="margin-top:16px;justify-content:space-between">
          <p class="muted small" style="margin:0">Tip: hover any control for 3 seconds — every setting explains itself.</p>
          <button class="btn btn-primary" id="paraRun" type="button" style="font-size:16px;padding:13px 26px">Paraphrase ✦</button>
        </div>
        <div id="paraLog" class="log" hidden style="margin-top:14px"></div>
      </section>
      ${examples.length ? `<section class="grid grid-3" style="margin-top:var(--gap)">${examples.map((ex) => `<button class="card tool-card" type="button" data-example="${ex.id}" style="text-align:left"><h3>${HF.esc(ex.title)}</h3><p>${HF.esc(ex.text.slice(0, 150))}…</p><span class="pill">Load sample</span></button>`).join("")}</section>` : ""}`;
    let mode = "standard";
    $$(".mode-pill", view).forEach((b) => b.addEventListener("click", () => {
      $$(".mode-pill", view).forEach((x) => { x.classList.remove("active"); x.setAttribute("aria-selected", "false"); });
      b.classList.add("active");
      b.setAttribute("aria-selected", "true");
      mode = b.dataset.mode;
    }));
    const input = $("#paraIn", view);
    const slider = $("#paraStrength", view);
    slider?.addEventListener("input", () => $("#paraStrengthVal", view).textContent = slider.value);
    HF.bindWordCounts(view);
    const fillSample = (text) => { input.value = text; input.dispatchEvent(new Event("input")); };
    $("#paraSample", view)?.addEventListener("click", () => fillSample(examples[0]?.text || "Artificial intelligence systems can process large volumes of information at remarkable speed."));
    $("#paraClear", view)?.addEventListener("click", () => { input.value = ""; input.dispatchEvent(new Event("input")); $("#paraOut", view).innerHTML = `<span class="muted">Cleared. Paste text to begin.</span>`; });
    $$("[data-example]", view).forEach((b) => b.addEventListener("click", () => fillSample(examples.find((x) => x.id === b.dataset.example)?.text || "")));
    window.addEventListener("hf:import", (e) => { if (document.getElementById("paraIn")) fillSample(e.detail.text); });
    $("#paraRun", view)?.addEventListener("click", async (ev) => {
      const text = input.value.trim();
      if (!text) { HF.toast("Paste some text first."); return; }
      const btn = ev.currentTarget;
      HF.setLoading(btn, true, "Paraphrasing…");
      const out = $("#paraOut", view);
      const log = $("#paraLog", view);
      log.hidden = false; log.textContent = "";
      try {
        const done = await HF.stream("/api/paraphrase/stream", { text, mode, strength: Number(slider.value), seed: 7 }, (event) => {
          log.textContent += `${event.message || event.type}\n`;
          if (event.type === "done" && event.result) {
            const r = event.result;
            out.innerHTML = HF.diffHighlight(text, r.output);
            $("#paraOutCount", view).textContent = `${HF.words(r.output)} words`;
            const changed = r.stats ? Math.round((1 - Math.min(1, Math.abs(r.stats.input_words - r.stats.output_words) / Math.max(1, r.stats.input_words))) * 35 + Math.min(60, (r.word_change_estimate || 0))) : 0;
            const chip = $("#paraChanged", view);
            chip.hidden = false;
            chip.textContent = `${Math.min(95, changed)}% changed · ${HF.esc(r.mode_label || mode)}`;
            HF.state.lastParaphrase = r.output;
          }
        });
        if (!done) throw new Error("No result returned");
        HF.toast("Paraphrase complete.", "ok");
      } catch (e) {
        // Fallback to the synchronous endpoint so the tool never hard-fails.
        try {
          const r = await HF.api("/api/paraphrase", { method: "POST", body: { text, mode, strength: Number(slider.value) } });
          out.innerHTML = HF.diffHighlight(text, r.output);
          HF.state.lastParaphrase = r.output;
          HF.toast("Paraphrase complete (sync fallback).", "ok");
        } catch (e2) { HF.toast(e2.message || e.message, "error"); }
      } finally { HF.setLoading(btn, false); }
    });
    $("#paraCopy", view)?.addEventListener("click", () => HF.copy(HF.state.lastParaphrase || $("#paraOut", view).innerText));
    $("#paraDownload", view)?.addEventListener("click", () => HF.download("paraphrase.txt", HF.state.lastParaphrase || $("#paraOut", view).innerText));
    $("#paraToDetector", view)?.addEventListener("click", () => { HF.state.handoffText = HF.state.lastParaphrase || input.value; location.hash = "#/detector"; });
    $("#paraToHumanizer", view)?.addEventListener("click", () => { HF.state.handoffText = HF.state.lastParaphrase || input.value; location.hash = "#/humanizer"; });
  };
})();
