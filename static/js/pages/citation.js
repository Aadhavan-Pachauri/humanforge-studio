(function () {
  const { $, $$, HF } = window;
  HF.pages.citation = async (view) => {
    view.innerHTML = `
      <section class="card">
        <div class="card-head"><div><h2>Citation Generator</h2><p class="muted" style="margin:0">Fill the fields once; switch styles instantly. Build a whole bibliography, then copy it into your document.</p></div>
          <div class="segmented" id="ctStyles">${["APA", "MLA", "CHICAGO", "IEEE", "VANCOUVER"].map((s, i) => `<button type="button" data-style="${s}" class="${i === 0 ? "active" : ""}">${s}</button>`).join("")}</div></div>
        <div class="grid grid-2">
          <div class="field"><label for="ctAuthors" data-tip-title="Authors" data-tip="One author per line or separated by commas. APA will shorten them to initials automatically.">Authors</label>
            <textarea id="ctAuthors" rows="3" placeholder="Jane Smith&#10;Alex Doe">Jane Smith
Alex Doe</textarea></div>
          <div class="grid grid-2" style="gap:0 14px">
            <div class="field"><label for="ctYear">Year</label><input id="ctYear" type="text" value="2024"></div>
            <div class="field"><label for="ctNumber" data-tip-title="Reference number" data-tip="Used by IEEE numbered styles. Keep it in sync with the order references appear in your text.">IEEE number</label><input id="ctNumber" type="number" value="1" min="1"></div>
            <div class="field" style="grid-column:span 2"><label for="ctTitle">Title</label><input id="ctTitle" type="text" value="Attention Is All You Need"></div>
          </div>
          <div class="field"><label for="ctSource">Journal / publisher / site</label><input id="ctSource" type="text" value="Advances in Neural Information Processing Systems"></div>
          <div class="field"><label for="ctDoi" data-tip-title="DOI or URL" data-tip="A bare DOI is expanded to a https://doi.org/ link in APA/IEEE. Paste a full URL for websites and preprints.">DOI or URL</label><div class="row"><input id="ctDoi" type="text" placeholder="10.48550/arXiv.1706.03762" style="flex:1"><button class="btn btn-sm" id="ctLookup" type="button">Fetch metadata</button></div></div>
        </div>
        <div class="row" style="justify-content:space-between;margin-top:6px">
          <span class="muted small">Tip: every field also accepts “n.d.” for no date.</span>
          <div class="row"><button class="btn btn-primary" id="ctRun" type="button">Format citation ❝</button><button class="btn btn-ghost" id="ctAdd" type="button">Add to bibliography</button></div>
        </div>
        <div class="card" id="ctPreview" style="margin-top:16px;background:var(--panel2)"><span class="muted">Your formatted citation will appear here.</span></div>
      </section>
      <section class="card" style="margin-top:var(--gap)">
        <div class="card-head"><div><h3>Bibliography</h3><p class="muted small" style="margin:0">Accumulates every citation you add. Switch style above to reformat the preview.</p></div>
          <div class="row"><button class="btn btn-sm btn-ghost" id="ctCopyAll" type="button">Copy all</button><button class="btn btn-sm btn-ghost" id="ctDownload" type="button">Download .txt</button><button class="btn btn-sm btn-danger" id="ctClear" type="button">Clear</button></div></div>
        <div id="ctList"><p class="muted">Bibliography is empty. Format a citation and choose “Add to bibliography”.</p></div>
      </section>`;
    let style = "APA";
    const bib = [];
    $$("#ctStyles button", view).forEach((b) => b.addEventListener("click", () => { $$("#ctStyles button", view).forEach((x) => x.classList.remove("active")); b.classList.add("active"); style = b.dataset.style; format(); }));
    async function format() {
      const authors = $("#ctAuthors", view).value.split(/\n|,/).map((s) => s.trim()).filter(Boolean);
      const payload = { authors, year: $("#ctYear", view).value.trim() || "n.d.", title: $("#ctTitle", view).value.trim(), source: $("#ctSource", view).value.trim(), doi_or_url: $("#ctDoi", view).value.trim(), style, number: Number($("#ctNumber", view).value || 1), save: false };
      const res = await HF.api("/api/citation", { method: "POST", body: payload });
      $("#ctPreview", view).innerHTML = `<div class="stat-label" style="margin-bottom:6px">${HF.esc(res.style)} reference</div><p style="margin:0;font-size:16px">${HF.esc(res.citation)}</p><div class="row" style="margin-top:10px"><button class="btn btn-sm btn-ghost" id="ctCopyOne" type="button">Copy this citation</button></div>`;
      $("#ctCopyOne", view)?.addEventListener("click", () => HF.copy(res.citation));
      HF.state.lastCitation = res.citation;
      return res;
    }
    $("#ctLookup", view)?.addEventListener("click", async (ev) => {
      const doi = $("#ctDoi", view).value.trim();
      if (!doi) { HF.toast("Enter a DOI first.", "error"); return; }
      HF.setLoading(ev.currentTarget, true, "Fetching…");
      try {
        const res = await HF.api(`/api/citation/lookup?doi=${encodeURIComponent(doi)}`);
        $("#ctAuthors", view).value = (res.authors || []).join("\n");
        $("#ctYear", view).value = res.year || "n.d.";
        $("#ctTitle", view).value = res.title || "";
        $("#ctSource", view).value = res.source || "";
        $("#ctDoi", view).value = res.doi_or_url || doi;
        await format();
        HF.toast("Metadata filled from OpenAlex.", "ok");
      } catch (e) { HF.toast(e.message, "error"); }
      finally { HF.setLoading(ev.currentTarget, false); }
    });
    $("#ctRun", view)?.addEventListener("click", async (ev) => { HF.setLoading(ev.currentTarget, true, "Formatting…"); try { await format(); } catch (e) { HF.toast(e.message, "error"); } finally { HF.setLoading(ev.currentTarget, false); } });
    $("#ctAdd", view)?.addEventListener("click", async () => {
      try {
        const res = await format();
        bib.push(res.citation);
        renderBib();
        HF.toast("Added to bibliography.", "ok");
      } catch (e) { HF.toast(e.message, "error"); }
    });
    function renderBib() {
      $("#ctList", view).innerHTML = bib.length ? `<ol style="margin:0;padding-left:22px">${bib.map((c) => `<li style="margin-bottom:10px">${HF.esc(c)}</li>`).join("")}</ol>` : `<p class="muted">Bibliography is empty.</p>`;
    }
    $("#ctCopyAll", view)?.addEventListener("click", () => HF.copy(bib.join("\n")));
    $("#ctDownload", view)?.addEventListener("click", () => HF.download("bibliography.txt", bib.join("\n")));
    $("#ctClear", view)?.addEventListener("click", () => { bib.length = 0; renderBib(); });
    format().catch(() => {});
  };
})();
