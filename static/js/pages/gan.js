(function () {
  const { $, $$, HF } = window;
  HF.pages.gan = async (view) => {
    let health = null;
    let system = null;
    try {
      [health, system] = await Promise.all([HF.api("/api/health"), HF.api("/api/system")]);
    } catch {}
    const ready = health?.readiness || null;
    const available = (flag) => !ready || ready.mode === "mock" || !!ready[flag];
    const opt = (value, label, flag) =>
      `<option value="${value}"${available(flag) ? "" : " disabled"}>${label}${available(flag) || !flag ? "" : " — not available"}</option>`;
    const modelOptions = [
      `<option value="auto">Auto (best available)</option>`,
      opt("flan-t5-base-style", "T5-base · Focus-2 · style + remote SFT (best rewrite)", "flan_t5_base_style_downloaded"),
      opt("style-stack", "Humanizer Stack v2 · Focus-2 drafts + cadence + critic", "flan_t5_base_style_downloaded"),
      opt("flan-t5-base-focus", "T5-base · Focus-1 · remote SFT (better meaning)", "flan_t5_base_focus_downloaded"),
      opt("flan-t5-base-gan", "T5-base · GAN adversarial (2 rounds)", "flan_t5_base_gan_downloaded"),
      opt("flan-t5-base-remote", "T5-base · Remote SFT v1 (experimental)", "flan_t5_base_remote_downloaded"),
      opt("flan-t5-base-cc", "T5-base · change-conditioned SFT (strength 0→100%)", "flan_t5_base_cc_downloaded"),
      opt("stack", "Humanizer Stack · drafts + cadence + critic", "flan_t5_base_ft_downloaded"),
      opt("rnn", "RNN Refiner Humanizer · 3-4 rounds", "rnn_humanizer_downloaded"),
      opt("flan-t5-base-ft", "T5-base · custom SFT copy", "flan_t5_base_ft_downloaded"),
      opt("flan-t5-base", "T5-base · danibor base (HF)", "flan_t5_base_downloaded"),
      opt("textsight-t5-base", "T5-base · textsightai", "textsight_t5_base_downloaded"),
      opt("t5", "T5-small · textsightai", "t5_small_downloaded"),
      opt("bart", "BART-large", "bart_downloaded"),
      opt("open4b", "Open Humanizer 4B (Metal, heavy)", "open4b_downloaded"),
      opt("12b", "12B Humanizer (GPU only)", "humanizer_downloaded"),
      opt("configured", "My endpoint", "custom_humanizer"),
    ].join("");
    const mem = system?.memory || {};
    const memLine = mem.process_rss_mb != null
      ? `Python process RSS ${mem.process_rss_mb} MB · loaded humanizer: ${(mem.loaded_humanizer_models || []).join(", ") || "none"} · shared detector`
      : "Memory telemetry unavailable (engine mode or platform)";

    view.innerHTML = `
      <section class="card">
        <div class="card-head"><div><h2>GAN Arena — generator vs discriminator</h2>
          <p class="muted" style="margin:0">Adversarial loop: the humanizer (generator) rewrites the current best text using the detector’s highlighted spans; the local AI detector (discriminator) re-scores it; a meaning judge accepts or rejects the candidate. Accepted drafts replace the best text, rejected ones are retried with feedback.</p></div>
          <span class="pill pill-blue" id="ganMem" title="Only one humanizer stays loaded at a time">${HF.esc(memLine)}</span></div>
        <div class="grid grid-4">
          <div class="field"><label for="ganModel">Generator (humanizer)</label><select id="ganModel">${modelOptions}</select></div>
          <div class="field"><label for="ganRounds">Max rounds</label><input id="ganRounds" type="number" min="1" max="5" value="3"></div>
          <div class="field"><label for="ganTarget">Detector target (stop if ≤)</label><input id="ganTarget" type="number" min="0.01" max="0.6" step="0.01" value="0.15"></div>
          <div class="field"><label for="ganMeaning">Meaning floor</label><input id="ganMeaning" type="number" min="0.4" max="0.95" step="0.01" value="0.72"></div>
        </div>
        <div class="grid grid-4">
          <div class="field"><label for="ganTone">Voice</label><select id="ganTone"><option value="natural">Natural</option><option value="casual">Casual</option><option value="professional">Professional</option><option value="academic">Academic</option><option value="journalistic">Journalistic</option><option value="storytelling">Storytelling</option></select></div>
          <div class="field"><label for="ganStrength">Edit strength <span id="ganStrengthVal" class="range-val">70</span></label><input id="ganStrength" type="range" min="0" max="100" step="5" value="70"></div>
          <div class="field"><label for="ganPasses">Passes per round</label><select id="ganPasses"><option value="1">1</option><option value="2" selected>2 (double run)</option><option value="3">3</option></select></div>
          <div class="field"><label for="ganTemp">Temperature <span id="ganTempVal" class="range-val">0.90</span></label><input id="ganTemp" type="range" min="0.5" max="1.2" step="0.05" value="0.9"></div>
        </div>
        <div class="editor-shell">
          <div class="editor-pane"><div class="pane-head"><h3>AI-written input</h3><span class="word-count" id="ganInCount">0 words</span></div>
            <textarea id="ganIn" data-words-for="ganInCount" placeholder="Paste AI-generated text to put through the adversarial loop…"></textarea>
            <div class="row" style="margin-top:10px"><button class="btn btn-sm btn-ghost" id="ganSample" type="button">Load sample</button><button class="btn btn-sm btn-ghost" id="ganClear" type="button">Clear</button><label class="row small muted"><input type="checkbox" id="ganPreserve" checked> Protect names &amp; numbers</label></div>
          </div>
          <div class="swap-col">⇄</div>
          <div class="editor-pane"><div class="pane-head"><h3>Best accepted text</h3><span class="word-count" id="ganOutCount">0 words</span></div>
            <div class="output-pane" id="ganOut"><span class="muted">The discriminator-approved rewrite appears here after a run.</span></div>
            <div class="row" style="margin-top:10px"><button class="btn btn-sm btn-ghost" id="ganCopy" type="button">Copy result</button><button class="btn btn-sm btn-ghost" id="ganToDetector" type="button">Check in Detector</button><button class="btn btn-sm btn-ghost" id="ganToHumanizer" type="button">Open in Humanizer Lab</button></div>
          </div>
        </div>
        <div class="row" style="margin-top:16px;justify-content:flex-end"><span id="ganStatus" class="muted small" role="status"></span><button class="btn btn-primary" id="ganRun" type="button" style="padding:13px 24px">Run adversarial loop</button></div>
      </section>
      <section id="ganResults" style="margin-top:var(--gap)"></section>`;

    const input = $("#ganIn", view);
    const strength = $("#ganStrength", view);
    const temp = $("#ganTemp", view);
    strength.oninput = () => { $("#ganStrengthVal", view).textContent = strength.value; };
    temp.oninput = () => { $("#ganTempVal", view).textContent = Number(temp.value).toFixed(2); };
    HF.bindWordCounts(view);
    let lastOutput = "";

    async function refreshMemory() {
      try {
        const sys = await HF.api("/api/system");
        const m = sys.memory || {};
        $("#ganMem", view).textContent = m.process_rss_mb != null
          ? `Python process RSS ${m.process_rss_mb} MB · loaded: ${(m.loaded_humanizer_models || []).join(", ") || "none"}`
          : "Memory telemetry unavailable";
      } catch {}
    }

    $("#ganSample", view).onclick = async () => {
      try {
        const data = await HF.api("/api/examples");
        input.value = data.documents?.[0]?.text || "";
        input.dispatchEvent(new Event("input"));
      } catch {}
    };
    $("#ganClear", view).onclick = () => { input.value = ""; input.dispatchEvent(new Event("input")); };
    $("#ganCopy", view).onclick = () => lastOutput ? HF.copy(lastOutput) : HF.toast("Run the loop first.");
    $("#ganToDetector", view).onclick = () => { if (!lastOutput) return HF.toast("Run the loop first."); HF.state.handoffText = lastOutput; location.hash = "#/detector"; };
    $("#ganToHumanizer", view).onclick = () => { if (!lastOutput) return HF.toast("Run the loop first."); HF.state.handoffText = lastOutput; location.hash = "#/humanizer"; };

    $("#ganRun", view).onclick = async (ev) => {
      const text = input.value.trim();
      if (!text) { input.focus(); return HF.toast("Paste text to run through the GAN loop."); }
      const btn = ev.currentTarget;
      const status = $("#ganStatus", view);
      HF.setLoading(btn, true, "Running adversarial loop…");
      status.textContent = "Round-based search: generator rewrites → discriminator scores → meaning judge decides. This can take a minute.";
      const rounds = Math.max(1, Math.min(5, Number($("#ganRounds", view).value || 3)));
      const body = {
        text,
        model: $("#ganModel", view).value || "auto",
        options: {
          tone: $("#ganTone", view).value,
          strength: Number(strength.value),
          temperature: Number(temp.value),
          top_p: 0.95,
          passes: Number($("#ganPasses", view).value || 2),
          preserve_entities: $("#ganPreserve", view).checked,
          keep_structure: true,
        },
        max_rounds: rounds,
        detector_target: Number($("#ganTarget", view).value || 0.15),
        meaning_floor: Number($("#ganMeaning", view).value || 0.72),
        patience: 1,
      };
      try {
        const res = await HF.api("/api/gan", { method: "POST", body });
        lastOutput = res.output || "";
        const out = $("#ganOut", view);
        out.textContent = lastOutput;
        $("#ganOutCount", view).textContent = `${HF.words(lastOutput)} words`;
        const pct = (x) => `${Math.round((Number(x) || 0) * 100)}%`;
        const before = res.before?.overall ?? 0;
        const after = res.after?.overall ?? 0;
        const rows = (res.rounds || []).map((r) => `<tr>
          <td>${r.index}</td>
          <td><strong>${pct(r.detector)}</strong></td>
          <td>${Number(r.meaning).toFixed(2)}</td>
          <td>${r.accepted ? '<span class="pill pill-ok">accepted</span>' : '<span class="pill pill-warn">rejected</span>'}</td>
          <td>${HF.esc(r.reason || "")}${r.text ? `<details style="margin-top:6px"><summary class="small muted">preview</summary><div class="small" style="white-space:pre-wrap;margin-top:4px">${HF.esc(String(r.text).slice(0, 600))}</div></details>` : ""}</td>
          <td class="muted small">${r.elapsed_ms ?? "—"} ms</td></tr>`).join("");
        $("#ganResults", view).innerHTML = `
          <div class="grid grid-4">
            <div class="card"><div class="gauge-wrap">${HF.ring(after, "AI SCORE", "")}<div><div class="stat-label">After adversarial loop</div><strong>${pct(after)}</strong><p class="muted small">Before: <strong>${pct(before)}</strong> · ${res.converged ? "target reached" : "target not reached"}</p></div></div></div>
            <div class="card metric-tile"><div class="stat-label">Rounds accepted</div><div class="v">${res.accepted_rounds ?? 0} / ${res.rounds?.length ?? 0}</div><p class="muted small">Meaning floor ${body.meaning_floor} · detector target ${pct(body.detector_target)}</p></div>
            <div class="card metric-tile"><div class="stat-label">Meaning retained</div><div class="v">${Number(res.meaning?.score ?? 0).toFixed(2)}</div><p class="muted small">similarity ${Number(res.meaning?.similarity ?? 0).toFixed(2)} · entity recall ${Number(res.meaning?.entity_recall ?? 0).toFixed(2)} · length ratio ${Number(res.meaning?.length_ratio ?? 0).toFixed(2)}</p></div>
            <div class="card metric-tile"><div class="stat-label">Generator + discriminator</div><div class="v" style="font-size:14px;word-break:break-word">${HF.esc(res.engine || "")}</div><p class="muted small">${res.elapsed_ms ?? 0} ms · single humanizer loaded at a time</p></div>
          </div>
          <div class="card" style="margin-top:var(--gap)"><div class="card-head"><h3>Round history</h3><span class="muted small">Generator → discriminator → meaning judge</span></div>
            <div style="overflow:auto"><table class="table"><thead><tr><th>#</th><th>Discriminator</th><th>Meaning</th><th>Decision</th><th>Reason / preview</th><th>Time</th></tr></thead><tbody>${rows || '<tr><td colspan="6" class="muted">No rounds ran.</td></tr>'}</tbody></table></div>
            <p class="muted small" style="margin-top:10px">Discriminator = local e5-small classifier at the current sensitivity (0.50). Scores are estimates; the meaning judge is a lexical overlap/entity/length heuristic. To train the generator and discriminator against each other offline, run <code>scripts/train_gan_adversarial.py</code>.</p></div>`;
        status.textContent = `Completed in ${res.elapsed_ms ?? 0} ms. Review names, numbers and meaning before use.`;
        refreshMemory();
      } catch (err) {
        status.textContent = "";
        HF.toast(`${err.message}${err.hint ? ` — ${err.hint}` : ""}`, "error");
      } finally {
        HF.setLoading(btn, false);
      }
    };
  };
})();
