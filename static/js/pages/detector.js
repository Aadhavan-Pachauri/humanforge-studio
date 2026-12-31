(function () {
  const { $, $$, HF } = window;
  HF.pages.detector = async (view) => {
    const vals = HF.settings?.values || {};

    // Mirrors app/engines/detector.py (span_threshold, apply_sensitivity).
    const LOGIT_SHIFT = 4.0;
    const clamp01 = (x) => Math.max(0, Math.min(1, Number(x) || 0));
    const thresholdFor = (s) => Math.max(0.05, Math.min(0.95, 0.90 - 0.50 * clamp01(s)));
    const shiftFor = (s) => LOGIT_SHIFT * (clamp01(s) - 0.5);
    const adjustScore = (p, s) => {
      const v = Math.max(1e-4, Math.min(1 - 1e-4, Number(p) || 0));
      const logit = Math.log(v / (1 - v)) + shiftFor(s);
      return 1 / (1 + Math.exp(-Math.max(-40, Math.min(40, logit))));
    };
    const adjustedSentences = (result, sensitivity) =>
      (result.sentences || []).map((row) => ({
        ...row,
        score: adjustScore(row.base_score ?? row.score, sensitivity),
      }));
    const overallFrom = (sentences, fallback = 0) => {
      if (!sentences?.length) return fallback;
      const weights = sentences.map((row) => Math.max(1, String(row.text || "").trim().split(/\s+/).filter(Boolean).length));
      const totalW = weights.reduce((a, b) => a + b, 0);
      const mean = sentences.reduce((a, row, i) => a + row.score * weights[i], 0) / totalW;
      const ordered = sentences.map((r) => r.score).sort((a, b) => a - b);
      const p90 = ordered[Math.min(ordered.length - 1, Math.floor(ordered.length * 0.9))];
      return Math.max(0, Math.min(1, 0.85 * mean + 0.15 * p90));
    };
    const verdictFor = (overall) =>
      overall >= 0.7 ? "Likely AI-generated" : overall >= 0.4 ? "Mixed signals" : "Likely human-written";
    const mergeSpans = (sentences, threshold) => {
      const spans = [];
      let current = null;
      for (const row of sentences || []) {
        if (row.score >= threshold) {
          if (current && row.start - current.end <= 3) {
            current.end = row.end;
            current.score = Math.max(current.score, row.score);
            current.text = current.text + " " + row.text;
          } else {
            if (current) spans.push(current);
            current = { start: row.start, end: row.end, score: row.score, label: "ai", text: row.text };
          }
        } else if (current) { spans.push(current); current = null; }
      }
      if (current) spans.push(current);
      return spans;
    };

    let lastResult = null;
    let lastText = "";
    let lastSensitivity = Number(vals["detection.sensitivity"] ?? 0.5);

    view.innerHTML = `
      <section class="card">
        <div class="card-head"><div><h2>AI Detector</h2><p class="muted" style="margin:0">Per-sentence probabilities from a local classifier (e5-small LoRA, 120 MB), scored in a 3-sentence context window. Sensitivity moves both the AI percentage and the underline threshold — instantly, without re-scanning.</p></div><span class="pill pill-blue" id="detEngine">detector</span></div>
        <div class="grid grid-3">
          <div class="field" style="grid-column:span 2"><label for="detSens" data-tip-title="Detection sensitivity" data-tip="Moves the decision point: 0 is strict (lower AI percentages, fewer flagged sentences); 0.5 is the calibrated default; 1 is aggressive (higher percentages, more flagged sentences).">Sensitivity <span class="range-val" id="detSensVal">${lastSensitivity.toFixed(2)}</span></label>
            <input id="detSens" type="range" min="0" max="1" step="0.05" value="${lastSensitivity}">
            <span class="muted tiny" id="detThreshLabel">Underline threshold: ${HF.pct(thresholdFor(lastSensitivity))} · probability shift ${shiftFor(lastSensitivity) >= 0 ? "+" : ""}${shiftFor(lastSensitivity).toFixed(2)} logit</span></div>
          <div class="field"><label for="detBackend" data-tip-title="Detector backend" data-tip="Classifier = fast local model. LLM judge = configured large model that explains itself, slower. Changing this needs a restart.">Backend</label>
            <select id="detBackend" disabled><option value="classifier" ${vals["detection.backend"] !== "llm" ? "selected" : ""}>Classifier</option><option value="llm" ${vals["detection.backend"] === "llm" ? "selected" : ""}>LLM judge</option></select><span class="muted tiny">Change in Settings (restart required)</span></div>
        </div>
        <div class="editor-shell">
          <div class="editor-pane"><div class="pane-head"><h3>Text to analyse</h3><span class="word-count" id="detInCount">0 words</span></div>
            <textarea id="detIn" data-words-for="detInCount" placeholder="Paste a passage, essay or full document…"></textarea>
            <div class="row" style="margin-top:10px"><button class="btn btn-sm btn-ghost" id="detSample" type="button">Load sample</button><button class="btn btn-sm btn-ghost" id="detClear" type="button">Clear</button></div>
          </div>
          <div class="swap-col">◎</div>
          <div class="editor-pane"><div class="pane-head"><h3>Highlighted result</h3><span class="word-count" id="detMeta">run detection</span></div>
            <div class="output-pane" id="detOut"><span class="muted">AI-flagged spans will be underlined here in red (high) or amber (borderline).</span></div>
            <div class="row" style="margin-top:10px"><button class="btn btn-sm btn-ghost" id="detToHumanizer" type="button">Send to Humanizer</button></div>
          </div>
        </div>
        <div class="row" style="margin-top:16px;justify-content:flex-end"><button class="btn btn-primary" id="detRun" type="button" style="padding:13px 24px">Detect AI content</button></div>
      </section>
      <section id="detResults" style="margin-top:var(--gap)"></section>`;

    const input = $("#detIn", view);
    const sensInput = $("#detSens", view);

    function updateSliderLabels() {
      const sensitivity = clamp01(sensInput.value);
      const shift = shiftFor(sensitivity);
      $("#detSensVal", view).textContent = sensitivity.toFixed(2);
      $("#detThreshLabel", view).textContent = `Underline threshold: ${HF.pct(thresholdFor(sensitivity))} (sensitivity ${sensitivity.toFixed(2)}) · probability shift ${shift >= 0 ? "+" : ""}${shift.toFixed(2)} logit`;
    }

    function renderResults() {
      if (!lastResult) return;
      const res = lastResult;
      const text = lastText;
      const sensitivity = lastSensitivity;
      const stats = res.stats || {};
      const cal = stats.calibration;
      const sentences = adjustedSentences(res, sensitivity);
      const threshold = thresholdFor(sensitivity);
      const spans = mergeSpans(sentences, threshold);
      const overall = overallFrom(sentences, Number(res.overall) || 0);
      const verdict = verdictFor(overall);
      const baseOverall = stats.base_overall ?? overallFrom(adjustedSentences(res, 0.5), overall);
      const tells = stats.top_tells || [];

      $("#detOut", view).innerHTML = HF.highlighted(text, spans, sentences);
      $("#detMeta", view).textContent = `${sentences.length} sentences · ${spans.length} flagged span(s) · threshold ${HF.pct(threshold)} (sensitivity ${sensitivity.toFixed(2)})`;
      $("#detResults", view).innerHTML = `
        <div class="grid grid-4">
          <div class="card"><div class="gauge-wrap"><div id="detRing">${HF.ring(overall, "AI SCORE", "")}</div><div><div class="stat-label">Overall AI probability</div><strong id="detOverallPct">${HF.pct(overall)}</strong><p class="muted small" id="detVerdict">${HF.esc(verdict)}</p><p class="muted tiny">Calibrated reference at sensitivity 0.50: ${HF.pct(baseOverall)}</p></div></div></div>
          <div class="card metric-tile"><div class="stat-label">Flagged spans</div><div class="v" id="detFlaggedCount">${spans.length}</div><p class="muted small">Threshold <span id="detThresholdValue">${HF.pct(threshold)}</span> · scales with sensitivity</p></div>
          <div class="card metric-tile"><div class="stat-label">Raw model score</div><div class="v">${stats.raw_overall != null ? HF.pct(stats.raw_overall) : HF.pct(overall)}</div><p class="muted small">${cal ? `Uncalibrated; Platt fit on RAID: a=${Number(cal.a).toFixed(2)}, b=${Number(cal.b).toFixed(2)}` : "No Platt calibration file"}</p></div>
          <div class="card metric-tile"><div class="stat-label">Model</div><div class="v" style="font-size:15px;word-break:break-word">${HF.esc(stats.model || res.engine)}</div><p class="muted small">${res.elapsed_ms} ms · ${stats.sentences_scored || 0} sentences scored</p></div>
        </div>
        <div class="grid grid-2" style="margin-top:var(--gap)">
          <div class="card"><div class="card-head"><h3>Sentence scores</h3><span class="muted small">Adjusted for sensitivity ${sensitivity.toFixed(2)} · click a row to locate it</span></div>
            <div style="max-height:420px;overflow:auto"><table class="table"><thead><tr><th>#</th><th>AI (current)</th><th>Raw</th><th>Sentence</th></tr></thead><tbody>
            ${sentences.map((s, i) => `<tr data-sent="${i}" style="cursor:pointer;${s.score >= threshold ? "background:rgba(217,108,63,.08)" : ""}"><td>${i + 1}</td><td style="min-width:110px">${HF.bar(s.score)}<strong>${HF.pct(s.score)}</strong></td><td class="muted">${s.raw_score != null ? HF.pct(s.raw_score) : "—"}</td><td>${HF.esc(s.text)}</td></tr>`).join("")}
            </tbody></table></div></div>
          <div class="card"><h3>Signals behind the score</h3>
            <p class="muted small">The classifier scores each sentence together with its neighbouring sentences. Platt calibration was fitted on 480 labelled RAID documents (240 human, 240 AI) — AUROC ${cal ? "0.9756" : "not calibrated"}. This is a model estimate, not proof of authorship.</p>
            ${tells.length ? `<div class="stat-label" style="margin:12px 0 8px">Top AI tells found</div><div class="chip-row">${tells.map(([w, c]) => `<span class="chip" data-tip-title="Tell: ${HF.esc(w)}" data-tip="This phrase appeared ${c} time(s). It is a common machine-writing marker, but a single hit is never proof.">${HF.esc(w)} ×${c}</span>`).join("")}</div>` : `<p class="muted">No strong lexical tells detected.</p>`}
            <div class="stat-label" style="margin:16px 0 8px">Document stats</div>
            <div class="code">words ${stats.words ?? "—"} · sentences ${stats.sentences ?? "—"} · paragraphs ${stats.paragraphs ?? "—"}
avg sentence ${stats.avg_sentence_words ?? "—"} words · stdev ${stats.sentence_stdev ?? "—"}
lexical diversity ${stats.lexical_diversity ?? "—"}
threshold curve: ${stats.threshold_curve ? Object.entries(stats.threshold_curve).map(([k, v]) => `${k}→${HF.pct(v)}`).join("  ") : "—"}</div>
            <p class="muted small">Sensitivity moves the decision point: below 0.5 the detector is stricter about calling text AI (lower percentages, fewer spans); above 0.5 it flags more. 0.5 is the RAID-calibrated default. At 0.5, about 90% of AI documents and ~90% of human documents in the RAID sample fall on the expected side — formal human writing (news, abstracts) is the main source of false positives, so always review before relying on a score.</p>
            <p class="muted small">Detection is probabilistic. Treat the score as evidence, not a verdict on authorship — and never use it alone for academic or employment decisions.</p>
          </div>
        </div>`;
      $$("#detResults tr[data-sent]", view).forEach((row) => row.addEventListener("click", () => {
        const s = sentences[Number(row.dataset.sent)];
        const out = $("#detOut", view);
        out.scrollTop = Math.max(0, (s.start / Math.max(1, text.length)) * out.scrollHeight - 60);
        HF.toast(`Sentence ${Number(row.dataset.sent) + 1}: ${HF.pct(s.score)} AI probability`);
      }));
    }

    function applySensitivity() {
      lastSensitivity = clamp01(sensInput.value);
      updateSliderLabels();
      renderResults();
    }

    sensInput?.addEventListener("input", applySensitivity);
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
        lastSensitivity = clamp01(sensInput.value);
        const res = await HF.api("/api/detect", { method: "POST", body: { text, sensitivity: lastSensitivity, granularity: "sentence" } });
        lastResult = res;
        lastText = text;
        $("#detEngine", view).textContent = res.engine;
        renderResults();
      } catch (e) { HF.toast(`${e.message}${e.hint ? ` — ${e.hint}` : ""}`, "error"); }
      finally { HF.setLoading(btn, false); }
    });
  };
})();
