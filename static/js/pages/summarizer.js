(function () {
  const { $, $$, HF } = window;
  HF.pages.summarizer = async (view) => {
    view.innerHTML = `
      <section class="card">
        <div class="card-head"><div><h2>Summarizer</h2><p class="muted" style="margin:0">Extractive summarisation: the strongest sentences, kept in original order, with the evidence shown.</p></div>
          <div class="segmented" role="group" aria-label="Summary length">
            <button type="button" data-level="short">Short</button><button type="button" data-level="medium" class="active">Medium</button><button type="button" data-level="long">Long</button>
          </div></div>
        <div class="editor-shell">
          <div class="editor-pane"><div class="pane-head"><h3>Document</h3><span class="word-count" id="sumInCount">0 words</span></div>
            <textarea id="sumIn" data-words-for="sumInCount" placeholder="Paste an article, chapter or report (at least a few sentences)…"></textarea>
            <div class="row" style="margin-top:10px"><button class="btn btn-sm btn-ghost" id="sumSample" type="button">Load sample</button></div></div>
          <div class="swap-col">≡</div>
          <div class="editor-pane"><div class="pane-head"><h3>Summary</h3><span class="word-count" id="sumMeta">—</span></div>
            <div class="output-pane" id="sumOut"><span class="muted">Your summary appears here as a paragraph, with bullet points and keywords alongside.</span></div>
            <div class="row" style="margin-top:10px"><button class="btn btn-sm btn-ghost" id="sumCopy" type="button">Copy summary</button><button class="btn btn-sm btn-ghost" id="sumDownload" type="button">Download .txt</button></div></div>
        </div>
        <div class="row" style="margin-top:16px;justify-content:flex-end"><button class="btn btn-primary" id="sumRun" type="button" style="padding:13px 24px">Summarize ≡</button></div>
      </section>
      <section id="sumResults" style="margin-top:var(--gap)"></section>`;
    let level = "medium";
    $$(".segmented button", view).forEach((b) => b.addEventListener("click", () => { $$(".segmented button", view).forEach((x) => x.classList.remove("active")); b.classList.add("active"); level = b.dataset.level; }));
    HF.bindWordCounts(view);
    const input = $("#sumIn", view);
    let examples = [];
    try { examples = (await HF.api("/api/examples")).documents || []; } catch {}
    $("#sumSample", view)?.addEventListener("click", () => { input.value = examples[0]?.text + "\n\n" + examples[1]?.text; input.dispatchEvent(new Event("input")); });
    window.addEventListener("hf:import", (e) => { if (document.getElementById("sumIn")) { input.value = e.detail.text; input.dispatchEvent(new Event("input")); } });
    $("#sumRun", view)?.addEventListener("click", async (ev) => {
      const text = input.value.trim();
      if (text.length < 20) { HF.toast("Paste a longer document first."); return; }
      HF.setLoading(ev.currentTarget, true, "Summarizing…");
      try {
        const res = await HF.api("/api/summarize", { method: "POST", body: { text, level } });
        HF.state.summary = res.summary;
        $("#sumOut", view).innerHTML = HF.esc(res.summary);
        $("#sumMeta", view).textContent = `${res.stats.summary_sentences}/${res.stats.original_sentences} sentences · ${Math.round((1 - res.stats.compression) * 100)}% shorter`;
        $("#sumResults", view).innerHTML = `
          <div class="grid grid-2">
            <div class="card"><h3>Bullet points</h3><ul>${res.bullets.map((b) => `<li style="margin-bottom:8px">${HF.esc(b)}</li>`).join("")}</ul>
              <div class="stat-label" style="margin:14px 0 8px">Keywords driving the summary</div><div class="chip-row">${(res.keywords || []).map((k) => `<span class="chip">${HF.esc(k)}</span>`).join("")}</div></div>
            <div class="card"><div class="card-head"><h3>Sentence evidence</h3><span class="muted small">Selected sentences are highlighted</span></div>
              <div style="max-height:420px;overflow:auto"><table class="table"><thead><tr><th>#</th><th>Kept?</th><th>Score</th><th>Sentence</th></tr></thead><tbody>
              ${res.sentences.map((s) => `<tr style="${s.selected ? "background:rgba(255,122,69,.08)" : ""}"><td>${s.index + 1}</td><td>${s.selected ? `<span class="pill pill-ok">kept</span>` : `<span class="pill">cut</span>`}</td><td style="min-width:90px">${HF.bar(s.score, "var(--violet)")}<span class="tiny muted">${s.score}</span></td><td>${HF.esc(s.text)}</td></tr>`).join("")}
              </tbody></table></div></div>
          </div>`;
      } catch (e) { HF.toast(e.message, "error"); }
      finally { HF.setLoading(ev.currentTarget, false); }
    });
    $("#sumCopy", view)?.addEventListener("click", () => HF.copy(HF.state.summary || $("#sumOut", view).innerText));
    $("#sumDownload", view)?.addEventListener("click", () => HF.download("summary.txt", HF.state.summary || $("#sumOut", view).innerText));
  };
})();
