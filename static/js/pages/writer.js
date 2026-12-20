(function () {
  const { $, $$, HF } = window;
  HF.pages.writer = async (view) => {
    view.innerHTML = `
      <section class="card">
        <div class="card-head"><div><h2>AI Writer</h2><p class="muted" style="margin:0">Give a topic; get a structured draft with introduction, analysis, implications and conclusion. Edit freely afterwards.</p></div><span class="pill pill-blue">DRAFT ENGINE</span></div>
        <div class="grid grid-3">
          <div class="field" style="grid-column:span 2"><label for="wrTopic" data-tip-title="Topic" data-tip="The subject of the piece. Specific topics produce better drafts: 'why sleep improves memory in teenagers' beats 'sleep'.">Topic</label>
            <input id="wrTopic" type="text" placeholder="e.g. why remote work changes how teams communicate" value="why libraries still matter in the age of AI"></div>
          <div class="field"><label for="wrTone" data-tip-title="Tone" data-tip="Natural keeps a neutral voice. Academic adds scholarly framing; casual loosens the opening.">Tone</label>
            <select id="wrTone"><option value="natural">Natural</option><option value="academic">Academic</option><option value="casual">Casual</option><option value="professional">Professional</option></select></div>
          <div class="field"><label for="wrLength" data-tip-title="Length" data-tip="Short = intro + conclusion. Medium adds analysis and implications. Long adds a counterpoints section.">Length</label>
            <select id="wrLength"><option value="short">Short</option><option value="medium" selected>Medium</option><option value="long">Long</option></select></div>
          <div class="field"><label for="wrSeed" data-tip-title="Seed" data-tip="Fixes the draft variant so the same topic regenerates identically. Change it to explore alternative drafts.">Seed</label>
            <input id="wrSeed" type="number" value="7" min="0" max="999999"></div>
          <div class="field" style="justify-content:flex-end"><button class="btn btn-primary" id="wrRun" type="button">Generate draft ✎</button></div>
        </div>
        <div class="chip-row" style="margin-bottom:12px">${["electric vehicles", "homework for young children", "ocean plastic", "learning a second language", "space exploration budgets"].map((t) => `<button class="chip" type="button" data-topic="${HF.esc(t)}">${HF.esc(t)}</button>`).join("")}</div>
        <div id="wrOut">${HF.emptyState("No draft yet", "Pick a topic above (or tap a chip) and generate your first structured draft.")}</div>
      </section>
      <section class="card" style="margin-top:var(--gap)">
        <div class="card-head"><div><h2>Improve existing text</h2><p class="muted" style="margin:0">A Grammarly-style clarity pass that keeps your facts and voice. Uses the configured writer model when available.</p></div></div>
        <div class="field"><label for="wrRewriteIn">Text to improve</label><textarea id="wrRewriteIn" rows="6" placeholder="Paste a paragraph that needs a clarity pass…"></textarea></div>
        <div class="row" style="justify-content:flex-end"><button class="btn btn-primary" id="wrRewriteRun" type="button">Improve writing</button></div>
        <div id="wrRewriteOut" style="margin-top:14px" aria-live="polite"></div>
      </section>`;
    $$("[data-topic]", view).forEach((b) => b.addEventListener("click", () => { $("#wrTopic", view).value = b.dataset.topic; }));
    $("#wrRewriteRun", view)?.addEventListener("click", async (ev) => {
      const text = $("#wrRewriteIn", view).value.trim();
      if (!text) { HF.toast("Paste text to improve first.", "error"); return; }
      HF.setLoading(ev.currentTarget, true, "Improving…");
      try {
        const res = await HF.api("/api/writer/rewrite", { method: "POST", body: { text, tone: $("#wrTone", view).value } });
        $("#wrRewriteOut", view).innerHTML = `<div class="output-pane" style="min-height:120px">${HF.esc(res.output)}</div><div class="row" style="margin-top:8px"><span class="pill">${HF.esc(res.engine)}</span><button class="btn btn-sm" id="wrRewriteCopy" type="button">Copy</button></div>`;
        $("#wrRewriteCopy", view)?.addEventListener("click", () => HF.copy(res.output));
      } catch (e) { HF.toast(e.message, "error"); }
      finally { HF.setLoading(ev.currentTarget, false); }
    });
    $("#wrRun", view)?.addEventListener("click", async (ev) => {
      const topic = $("#wrTopic", view).value.trim();
      if (topic.length < 3) { HF.toast("Give the writer a topic first."); return; }
      HF.setLoading(ev.currentTarget, true, "Drafting…");
      try {
        const res = await HF.api("/api/writer", { method: "POST", body: { topic, tone: $("#wrTone", view).value, length: $("#wrLength", view).value, seed: Number($("#wrSeed", view).value || 7) } });
        HF.state.article = res.text;
        $("#wrOut", view).innerHTML = `
          <div class="space-between" style="margin-bottom:12px"><div><h3 style="margin:0">${HF.esc(res.title)}</h3><span class="muted small">${res.words} words · ${res.sections.length} sections · keywords: ${HF.esc(res.keywords.join(", "))}</span></div>
          <div class="row"><button class="btn btn-sm btn-ghost" id="wrCopy" type="button">Copy</button><button class="btn btn-sm btn-ghost" id="wrDownload" type="button">Download .txt</button><button class="btn btn-sm btn-ghost" id="wrSpeak" type="button">Listen</button><button class="btn btn-sm btn-primary" id="wrToPara" type="button">Improve with Paraphraser</button></div></div>
          ${res.sections.map((s) => `<div class="card" style="margin-bottom:12px;padding:16px"><h4 style="margin:0 0 6px;color:var(--blue)">${HF.esc(s.heading)}</h4><p style="margin:0">${HF.esc(s.text)}</p></div>`).join("")}
          <p class="muted small">Drafts are starting points. Add your own examples, citations and voice — then run the Grammar Checker and AI Detector before publishing.</p>`;
        $("#wrCopy", view)?.addEventListener("click", () => HF.copy(res.text));
        $("#wrDownload", view)?.addEventListener("click", () => HF.download("article.txt", res.text));
        $("#wrSpeak", view)?.addEventListener("click", () => HF.speak(res.text));
        $("#wrToPara", view)?.addEventListener("click", () => { HF.state.handoffText = res.text; location.hash = "#/paraphrase"; });
      } catch (e) { HF.toast(e.message, "error"); }
      finally { HF.setLoading(ev.currentTarget, false); }
    });
  };
})();
