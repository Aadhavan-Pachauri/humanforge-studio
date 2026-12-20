(function () {
  const { $, $$, HF } = window;
  HF.pages.grammar = async (view) => {
    view.innerHTML = `
      <section class="card">
        <div class="card-head"><div><h2>Grammar Checker</h2><p class="muted" style="margin:0">Spelling, subject–verb agreement, a/an, punctuation spacing, repeated words and capitalisation — every issue explains itself.</p></div><span class="pill pill-ok">100% LOCAL</span></div>
        <div class="editor-pane"><div class="pane-head"><h3>Your text</h3><span class="word-count" id="grCount">0 words</span></div>
          <textarea id="grIn" data-words-for="grCount" rows="9" placeholder="Paste a paragraph — try: “teh report was recieved by we. i think its definately good. the the result is…”"></textarea></div>
        <div class="row" style="margin-top:14px;justify-content:space-between">
          <button class="btn btn-ghost btn-sm" id="grSample" type="button">Load flawed sample</button>
          <button class="btn btn-primary" id="grRun" type="button" style="padding:12px 22px">Check grammar ✓</button>
        </div>
      </section>
      <section id="grResults" style="margin-top:var(--gap)">${HF.emptyState("No check yet", "Run the checker and every issue will appear here with a one-click fix.")}</section>`;
    HF.bindWordCounts(view);
    const input = $("#grIn", view);
    $("#grSample", view)?.addEventListener("click", () => { input.value = "teh report was recieve by we yesterday. i think the the result is definately a important milestone ,and it should be seperate from goverment data. an university team will adress it tommorow."; input.dispatchEvent(new Event("input")); });
    window.addEventListener("hf:import", (e) => { if (document.getElementById("grIn")) { input.value = e.detail.text; input.dispatchEvent(new Event("input")); } });
    $("#grRun", view)?.addEventListener("click", async (ev) => {
      const text = input.value.trim();
      if (!text) { HF.toast("Paste text first."); return; }
      HF.setLoading(ev.currentTarget, true, "Checking…");
      try {
        const res = await HF.api("/api/grammar", { method: "POST", body: { text } });
        HF.state.grammar = res;
        const byCat = res.summary || {};
        const highlighted = (() => {
          let html = "", pos = 0;
          const issues = [...res.issues].sort((a, b) => a.start - b.start);
          for (const i of issues) {
            if (i.start < pos) continue;
            html += HF.esc(text.slice(pos, i.start)) + `<mark class="grammar" title="${HF.esc(i.issue)} → ${HF.esc(i.suggestion)}">${HF.esc(text.slice(i.start, i.end))}</mark>`;
            pos = i.end;
          }
          return html + HF.esc(text.slice(pos));
        })();
        $("#grResults", view).innerHTML = `
          <div class="grid grid-3">
            <div class="card"><div class="gauge-wrap">${HF.ring(res.score / 100, "SCORE", "/ 100")}<div><div class="stat-label">Writing score</div><strong>${res.score} / 100</strong><p class="muted small">${res.issues.length} issue${res.issues.length === 1 ? "" : "s"} in ${res.stats.words} words<br>Engine: ${HF.esc(res.engine || "local")}</p></div></div></div>
            <div class="card"><h3>By category</h3>${Object.entries(byCat).length ? Object.entries(byCat).map(([c, n]) => `<div class="space-between" style="padding:6px 0;border-bottom:1px solid var(--line)"><span>${HF.esc(c)}</span><span class="pill pill-warn">${n}</span></div>`).join("") : `<p class="muted">No issues categorised.</p>`}</div>
            <div class="card"><h3>Corrected text</h3><p class="muted small">All suggestions applied. Review before you publish — context always wins.</p><div class="output-pane" style="min-height:120px" id="grCorrected">${HF.esc(res.corrected)}</div><div class="row" style="margin-top:10px"><button class="btn btn-sm btn-primary" id="grApply" type="button">Use corrected text</button><button class="btn btn-sm btn-ghost" id="grCopy" type="button">Copy</button></div></div>
          </div>
          <div class="grid grid-2" style="margin-top:var(--gap)">
            <div class="card"><h3>Highlighted text</h3><div class="highlighted">${highlighted}</div></div>
            <div class="card"><div class="card-head"><h3>Issues (${res.issues.length})</h3><span class="muted small">Click “Fix” to patch just that word</span></div>
              <div style="max-height:460px;overflow:auto" id="grIssues">
              ${res.issues.length ? res.issues.map((i, idx) => `<div class="issue-card ${i.category === "Spelling" ? "error" : ""}"><div class="space-between"><strong>${HF.esc(i.issue)}</strong><span class="pill">${HF.esc(i.category)}</span></div><p class="muted small" style="margin:6px 0">${HF.esc(i.explanation)}</p><div class="row"><span class="chip" style="text-decoration:line-through">${HF.esc(i.text)}</span><span>→</span><span class="chip" style="border-color:rgba(47,230,168,.5);color:var(--green)">${HF.esc(i.suggestion)}</span><button class="btn btn-sm btn-ghost" data-fix="${idx}" type="button">Fix this one</button></div></div>`).join("") : `<div class="issue-card ok"><strong>Clean!</strong><p class="muted small" style="margin:4px 0">No issues found. This text is ready to publish.</p></div>`}
              </div></div>
          </div>`;
        $("#grApply", view)?.addEventListener("click", () => { input.value = res.corrected; input.dispatchEvent(new Event("input")); HF.toast("Corrected text loaded into the editor.", "ok"); });
        $("#grCopy", view)?.addEventListener("click", () => HF.copy(res.corrected));
        $$("#grIssues [data-fix]", view).forEach((b) => b.addEventListener("click", () => {
          const issue = res.issues[Number(b.dataset.fix)];
          input.value = input.value.slice(0, issue.start) + issue.suggestion + input.value.slice(issue.end);
          input.dispatchEvent(new Event("input"));
          HF.toast("Fix applied. Re-run the checker to refresh.", "ok");
        }));
      } catch (e) { HF.toast(e.message, "error"); }
      finally { HF.setLoading(ev.currentTarget, false); }
    });
  };
})();
