(function () {
  const { $, $$, HF } = window;
  HF.pages.detector = async (view) => {
    const vals = HF.settings?.values || {};
    view.innerHTML = `
      <section class="card">
        <div class="card-head"><div><h2>AI Detector</h2><p class="muted" style="margin:0">Per-sentence probabilities, underlined AI spans and an overall score. Works on book-length text via sliding windows.</p></div><span class="pill pill-blue" id="detEngine">detector</span></div>
        <div class="grid grid-3">
          <div class="field" style="grid-column:span 2"><label for="detSens" data-tip-title="Detection sensitivity" data-tip="Moves the threshold for underlining a sentence. Higher sensitivity flags more text; the overall probability does not change.">Sensitivity <span class="range-val" id="detSensVal">${vals["detection.sensitivity"] ?? 0.5}</span></label>
            <input id="detSens" type="range" min="0" max="1" step="0.05" value="${vals["detection.sensitivity"] ?? 0.5}"></div>
          <div class="field"><label for="detBackend" data-tip-title="Detector backend" data-tip="Classifier = fast calibrated token probabilities. LLM judge = second 12B Q4 model that explains itself, slower. Changing this needs a restart.">Backend</label>
            <select id="detBackend" disabled><option value="classifier" ${vals["detection.backend"] !== "llm" ? "selected" : ""}>Classifier</option><option value="llm" ${vals["detection.backend"] === "llm" ? "selected" : ""}>12B LLM judge</option></select><span class="muted tiny">Change in Settings (restart required)</span></div>
        </div>
        <div class="editor-shell">
          <div class="editor-pane"><div class="pane-head"><h3>Text to analyse</h3><span class="word-count" id="detInCount">0 words</span></div>
            <textarea id="detIn" data-words-for="detInCount" placeholder="Paste a passage, essay or full document…"></textarea>
            <div class="row" style="margin-top:10px"><button class="btn btn-sm btn-ghost" id="detSample" type="button">Load sample</button><button class="btn btn-sm btn-ghost" id="detClear" type="button">Clear</button></div>
          </div>
          <div class="swap-col">◎</div>
          <div class="editor-pane"><div class="pane-head"><h3>Highlighted result</h3><span class="word-count" id="detMeta">run detection</span></div>
            <div class="output-pane" id="detOut"><span class="muted">AI-flagged spans will be underlined here in red (high) or amber (borderline).</span></div>
            <div class="row" style="margin-top:10px"><button class="btn btn-sm btn-ghost" id="detToHumanizer" type="button">Send to Humanizer Lab</button></div>
          </div>
        </div>
        <div class="row" style="margin-top:16px;justify-content:flex-end"><button class="btn btn-primary" id="detRun" type="button" style="padding:13px 24px">Detect AI content ◎</button></div>
      </section>
      <section id="detResults" style="margin-top:var(--gap)"></section>`;
    const input = $("#detIn", view);
    $("#detSens", view)?.addEventListener("input", (e) => $("#detSensVal", view).textContent = e.target.value);
    HF.bindWordCounts(view);
    if (HF.state.handoffText) { input.value = HF.state.handoffText; input.dispatchEvent(new Event("input")); HF.state.handoffText = null; }
    let examples = [];
    try { examples = (await HF.api("/api/examples")).documents || []; } catch {}
    $("#detSample", view)?.addEventListener("click", () => { input.value = examples[1]?.text || ""; input.dispatchEvent(new Event("input")); });
    $("#detClear", view)?.addEventListener("click", () => { input.value = ""; input.dispatchEvent(new Event("input")); });
    window.addEventListener("hf:import", (e) => { if (document.getElementById("detIn")) { input.value = e.detail.text; input.dispatchEvent(new Event("input")); } });
    $("#detToHumanizer", view)?.addEventListener("click", () => { HF.state.handoffText = input.value; location.hash = "#/humanizer"; });
    $("#detRun", view)?.addEventListener("click", async (ev) => {
      const text = input.value.trim();
      if (!text) { HF.toast("Paste text to analyse first."); return; }
      const btn = ev.currentTarget;
      HF.setLoading(btn, true, "Scanning…");
      try {
        const res = await HF.api("/api/detect", { method: "POST", body: { text, sensitivity: Number($("#detSens", view).value), granularity: "sentence" } });
        $("#detEngine", view).textContent = res.engine;
        $("#detOut", view).innerHTML = HF.highlighted(text, res.spans, res.sentences);
        $("#detMeta", view).textContent = `${res.sentences?.length || 0} sentences · ${res.elapsed_ms} ms`;
        const stats = res.stats || {};
        const tells = stats.top_tells || [];
        $("#detResults", view).innerHTML = `
          <div class="grid grid-4">
            <div class="card"><div class="gauge-wrap">${HF.ring(res.overall, "AI SCORE", "")}<div><div class="stat-label">Overall AI probability</div><strong>${HF.pct(res.overall)}</strong><p class="muted small">${HF.esc(res.verdict)}</p></div></div></div>
            <div class="card metric-tile"><div class="stat-label">Flagged spans</div><div class="v">${res.spans?.length || 0}</div><p class="muted small">Threshold ${HF.pct(stats.span_threshold ?? 0.55)}</p></div>
            <div class="card metric-tile"><div class="stat-label">Burstiness (stdev)</div><div class="v">${stats.sentence_stdev ?? "—"}</div><p class="muted small">Humans vary sentence length; machines often don't.</p></div>
            <div class="card metric-tile"><div class="stat-label">Readability</div><div class="v">${stats.flesch_reading_ease ?? "—"}</div><p class="muted small">Flesch ease · ${stats.words ?? HF.words(text)} words</p></div>
          </div>
          <div class="grid grid-2" style="margin-top:var(--gap)">
            <div class="card"><div class="card-head"><h3>Sentence scores</h3><span class="muted small">Click a row to locate it</span></div>
              <div style="max-height:420px;overflow:auto"><table class="table"><thead><tr><th>#</th><th>AI</th><th>Sentence</th></tr></thead><tbody>
              ${(res.sentences || []).map((s, i) => `<tr data-sent="${i}" style="cursor:pointer"><td>${i + 1}</td><td style="min-width:110px">${HF.bar(s.score)}<strong>${HF.pct(s.score)}</strong></td><td>${HF.esc(s.text)}</td></tr>`).join("")}
              </tbody></table></div></div>
            <div class="card"><h3>Signals behind the score</h3>
              <p class="muted small">Uniform rhythm, generic transitions, hedged filler and low vocabulary burstiness push the score up. Short fragments, questions and concrete detail pull it down.</p>
              ${tells.length ? `<div class="stat-label" style="margin:12px 0 8px">Top AI tells found</div><div class="chip-row">${tells.map(([w, c]) => `<span class="chip" data-tip-title="Tell: ${HF.esc(w)}" data-tip="This phrase appeared ${c} time(s). It is a common machine-writing marker, but a single hit is never proof.">${HF.esc(w)} ×${c}</span>`).join("")}</div>` : `<p class="muted">No strong lexical tells detected.</p>`}
              <div class="stat-label" style="margin:16px 0 8px">Document stats</div>
              <div class="code">words ${stats.words ?? "—"} · sentences ${stats.sentences ?? "—"} · paragraphs ${stats.paragraphs ?? "—"}\navg sentence ${stats.avg_sentence_words ?? "—"} words · stdev ${stats.sentence_stdev ?? "—"}\nlexical diversity ${stats.lexical_diversity ?? "—"} · mean sentence AI ${stats.mean_sentence_score ? HF.pct(stats.mean_sentence_score) : "—"}</div>
              <p class="muted small">Detection is probabilistic. Treat the score as evidence, not a verdict on authorship — and never use it alone for academic or employment decisions.</p>
            </div>
          </div>`;
        $$("#detResults tr[data-sent]", view).forEach((row) => row.addEventListener("click", () => {
          const s = res.sentences[Number(row.dataset.sent)];
          const out = $("#detOut", view);
          out.scrollTop = Math.max(0, (s.start / Math.max(1, text.length)) * out.scrollHeight - 60);
          HF.toast(`Sentence ${Number(row.dataset.sent) + 1}: ${HF.pct(s.score)} AI probability`);
        }));
      } catch (e) { HF.toast(`${e.message}${e.hint ? ` — ${e.hint}` : ""}`, "error"); }
      finally { HF.setLoading(btn, false); }
    });
  };
})();
