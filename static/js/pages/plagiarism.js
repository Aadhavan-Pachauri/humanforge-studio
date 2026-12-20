(function () {
  const { $, $$, HF } = window;
  HF.pages.plagiarism = async (view) => {
    view.innerHTML = `
      <section class="card">
        <div class="card-head"><div><h2>Similarity checker</h2><p class="muted" style="margin:0">Compare supplied text locally, or search scholarly titles and abstracts online.</p></div></div>
        <div class="field"><label for="plIn" data-tip-title="Text to check" data-tip="The document you want to verify. Longer text gives more reliable percentages.">Text to check</label>
          <textarea id="plIn" rows="7" placeholder="Paste the text you want to check…"></textarea></div>
        <div id="plSources"></div>
        <div class="row" style="margin:10px 0"><button class="btn btn-sm btn-ghost" id="plAdd" type="button">+ Add source document</button>
          <label class="row muted small"><input type="checkbox" id="plHistory" checked> Also compare against my local history</label></div>
        <div class="card" style="margin:12px 0"><strong>Online scholarly search</strong><p class="muted small">Search OpenAlex for matching five-word phrases in titles and available abstracts. This does not search the whole web or full text. Up to three short excerpts will be sent to OpenAlex.</p><label class="row small"><input type="checkbox" id="plConsent"> I agree to send these excerpts to OpenAlex.</label></div>
        <div class="row" style="justify-content:flex-end"><button class="btn" id="plWeb" type="button">Search scholarly sources</button><button class="btn btn-primary" id="plRun" type="button">Compare local sources</button></div>
      </section>
      <section id="plWebResults" style="margin-top:var(--gap)" aria-live="polite"></section>
      <section id="plResults" style="margin-top:var(--gap)">${HF.emptyState("Nothing checked yet", "Add a source, search online, or compare your local history.")}</section>`;
    const srcRoot = $("#plSources", view);
    let counter = 0;
    function addSource(title = "", text = "") {
      counter++;
      const wrap = document.createElement("div");
      wrap.className = "card";
      wrap.style.marginBottom = "12px"; wrap.style.padding = "14px";
      wrap.innerHTML = `<div class="space-between" style="margin-bottom:8px"><strong>Source ${counter}</strong><button class="btn btn-sm btn-danger" type="button" data-remove>Remove</button></div>
        <div class="field"><label>Title</label><input type="text" data-src-title value="${HF.esc(title)}" placeholder="e.g. Lecture notes, Week 3"></div>
        <div class="field" style="margin:0"><label>Source text</label><textarea rows="4" data-src-text placeholder="Paste the comparison document…">${HF.esc(text)}</textarea></div>`;
      wrap.querySelector("[data-remove]").addEventListener("click", () => wrap.remove());
      srcRoot.appendChild(wrap);
    }
    addSource("Sample reference paragraph", "The committee decided that libraries remain essential public spaces because they provide quiet study areas, free internet access, and support for local communities. Reading programmes for children were also praised for building early literacy skills across the region.");
    $("#plAdd", view)?.addEventListener("click", () => addSource());
    $("#plWeb", view)?.addEventListener("click", async (ev) => {
      const text = $("#plIn", view).value.trim();
      if (text.length < 20) { HF.toast("Add the text you want to check.", "error"); return; }
      if (!$("#plConsent", view).checked) { HF.toast("Agree to send excerpts before searching online.", "error"); return; }
      HF.setLoading(ev.currentTarget, true, "Searching sources…");
      const root = $("#plWebResults", view);
      try {
        const res = await HF.api("/api/plagiarism/web", { method: "POST", body: { text, consent: true } });
        root.innerHTML = `<div class="card"><h3>OpenAlex results</h3><p class="muted small">${HF.esc(res.scope || "")} ${res.searched} of ${res.queries.length} excerpts searched.</p>${res.warning ? `<p role="alert">${HF.esc(res.warning)}</p>` : ""}${res.results.length ? res.results.map((r) => `<article class="issue-card"><strong>${HF.esc(r.title)}</strong>${r.year ? ` <span class="muted">(${HF.esc(r.year)})</span>` : ""}<p class="small">${r.score}% of the document's unique five-word phrases match this title or abstract.</p><p class="muted small">Matched phrases: ${r.matches.map((m) => `“${HF.esc(m)}”`).join(", ")}</p><a href="${HF.esc(r.url)}" target="_blank" rel="noopener noreferrer">Open source ↗</a></article>`).join("") : `<p>${res.searched ? "No exact five-word matches found in these returned records. This does not establish originality." : "No search completed. Check the error above and try again."}</p>`}</div>`;
      } catch (e) { root.innerHTML = `<div class="card" role="alert">Search failed: ${HF.esc(e.message)}</div>`; }
      finally { HF.setLoading(ev.currentTarget, false); }
    });
    $("#plRun", view)?.addEventListener("click", async (ev) => {
      const text = $("#plIn", view).value.trim();
      if (text.length < 20) { HF.toast("Paste at least a few sentences to check."); return; }
      const sources = $$("#plSources [data-src-text]", view).map((ta, i) => {
        const card = ta.closest(".card");
        return { title: card.querySelector("[data-src-title]").value || `Source ${i + 1}`, text: ta.value.trim(), url: "" };
      }).filter((s) => s.text);
      HF.setLoading(ev.currentTarget, true, "Comparing…");
      try {
        const res = await HF.api("/api/plagiarism", { method: "POST", body: { text, sources, include_history: $("#plHistory", view).checked } });
        const level = res.overall >= 50 ? "pill-bad" : res.overall >= 20 ? "pill-warn" : "pill-ok";
        $("#plResults", view).innerHTML = `
          <div class="grid grid-3">
            <div class="card"><div class="gauge-wrap">${HF.ring(res.overall / 100, "SIMILARITY", "%")}<div><div class="stat-label">Highest source similarity</div><strong>${res.overall}%</strong><p class="muted small">Five-gram overlap. Common phrases and quotes inflate this — always inspect matches.</p></div></div></div>
            <div class="card"><h3>Sources ranked</h3>${res.sources.length ? res.sources.map((s) => `<div class="space-between" style="padding:8px 0;border-bottom:1px solid var(--line)"><span>${HF.esc(s.title)}</span><span class="pill ${s.score >= 50 ? "pill-bad" : s.score >= 20 ? "pill-warn" : "pill-ok"}">${s.score}%</span></div>${HF.bar(s.score / 100)}`).join("") : `<p class="muted">No overlapping sources found.</p>`}</div>
            <div class="card"><h3>Local comparison</h3><span class="pill ${level}">${res.overall >= 50 ? "High overlap in supplied sources" : res.overall >= 20 ? "Some overlap in supplied sources" : "Little overlap in supplied sources"}</span><p class="muted small" style="margin-top:12px">Matches found: <strong>${res.matches.length}</strong>. This result does not determine whether plagiarism occurred.</p></div>
          </div>
          <div class="card" style="margin-top:var(--gap)"><h3>Matched sentences</h3>${res.matches.length ? res.matches.map((m) => `<div class="issue-card"><div class="space-between"><strong>${HF.esc(m.source)}</strong><span class="pill">confidence ${Math.round(m.confidence * 100)}%</span></div><p style="margin:8px 0 0">“${HF.esc(m.sentence)}”</p></div>`).join("") : `<p class="muted">No sentence-level matches. Similarity may still exist at phrase level — see the source scores.</p>`}</div>`;
      } catch (e) { HF.toast(e.message, "error"); }
      finally { HF.setLoading(ev.currentTarget, false); }
    });
  };
})();
