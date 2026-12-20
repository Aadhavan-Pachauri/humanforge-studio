(function () {
  const { $, $$, HF } = window;
  const kindLabels = { paraphrase: "Paraphraser", humanize: "Humanizer", gan: "GAN Lab", detect: "Detector", grammar: "Grammar", summarize: "Summarizer", writer: "Writer", citation: "Citation", plagiarism: "Plagiarism", translate: "Translator" };
  HF.pages.history = async (view) => {
    view.innerHTML = `
      <section class="card">
        <div class="card-head"><div><h2>History</h2><p class="muted" style="margin:0">Every completed run, stored locally in SQLite. Click a row to restore it.</p></div>
          <div class="row"><button class="btn btn-sm btn-ghost" id="hiExport" type="button">Export JSON</button><button class="btn btn-sm btn-danger" id="hiClear" type="button">Clear all</button></div></div>
        <div class="grid grid-3">
          <div class="field"><label for="hiKind">Tool</label><select id="hiKind"><option value="">All tools</option>${Object.entries(kindLabels).map(([k, v]) => `<option value="${k}">${v}</option>`).join("")}</select></div>
          <div class="field"><label for="hiQ">Search</label><input id="hiQ" type="search" placeholder="Search titles and text…"></div>
          <div class="field" style="justify-content:flex-end"><button class="btn btn-primary" id="hiRefresh" type="button">Refresh</button></div>
        </div>
        <div id="hiCounts" class="chip-row" style="margin-bottom:12px"></div>
        <div id="hiTableWrap"><p class="muted">Loading history…</p></div>
      </section>
      <section id="hiDetail" style="margin-top:var(--gap)"></section>`;
    async function load() {
      const kind = $("#hiKind", view).value;
      const q = $("#hiQ", view).value.trim();
      const params = new URLSearchParams({ limit: "100" });
      if (kind) params.set("kind", kind);
      if (q) params.set("q", q);
      const data = await HF.api(`/api/history?${params}`);
      $("#hiCounts", view).innerHTML = Object.entries(data.counts || {}).map(([k, n]) => `<span class="chip">${HF.esc(kindLabels[k] || k)} · ${n}</span>`).join("") || `<span class="chip">0 runs</span>`;
      $("#hiTableWrap", view).innerHTML = data.items.length ? `
        <div style="overflow:auto"><table class="table"><thead><tr><th>#</th><th>Tool</th><th>Title</th><th>When</th><th>Output preview</th><th></th></tr></thead><tbody>
        ${data.items.map((r) => `<tr><td>${r.id}</td><td><span class="pill pill-blue">${HF.esc(kindLabels[r.kind] || r.kind)}</span></td><td><button class="btn btn-ghost btn-sm" data-open="${r.id}" type="button" style="padding:0;border:0;text-align:left;font-weight:700">${HF.esc(r.title)}</button></td><td class="muted">${HF.esc(r.created_at.replace("T", " ").slice(0, 16))}</td><td class="muted small">${HF.esc(r.output_preview.slice(0, 110))}…</td><td><button class="btn btn-sm btn-danger" data-del="${r.id}" type="button">Delete</button></td></tr>`).join("")}
        </tbody></table></div>` : HF.emptyState("No runs found", "Run any tool and it will be saved here automatically (toggle in Settings → Interface → Autosave runs).");
      $$("[data-open]", view).forEach((b) => b.addEventListener("click", () => openRun(Number(b.dataset.open))));
      $$("[data-del]", view).forEach((b) => b.addEventListener("click", async () => {
        await HF.api(`/api/history/${b.dataset.del}`, { method: "DELETE" });
        HF.toast("Run deleted.", "ok");
        load();
      }));
    }
    async function openRun(id) {
      const run = await HF.api(`/api/history/${id}`);
      $("#hiDetail", view).innerHTML = `
        <div class="card">
          <div class="card-head"><div><h3>#${run.id} · ${HF.esc(kindLabels[run.kind] || run.kind)}</h3><p class="muted small" style="margin:0">${HF.esc(run.created_at)}</p></div>
            <div class="row"><button class="btn btn-sm btn-ghost" id="hiCopyOut" type="button">Copy output</button><button class="btn btn-sm btn-ghost" id="hiDownload" type="button">Download both (.txt)</button></div></div>
          <div class="grid grid-2">
            <div><div class="stat-label" style="margin-bottom:6px">Input</div><div class="output-pane" style="min-height:180px">${HF.esc(run.input_text)}</div></div>
            <div><div class="stat-label" style="margin-bottom:6px">Output</div><div class="output-pane" style="min-height:180px">${HF.esc(run.output_text)}</div></div>
          </div>
          ${Object.keys(run.meta || {}).length ? `<div class="stat-label" style="margin:14px 0 6px">Metadata</div><div class="code">${HF.esc(JSON.stringify(run.meta, null, 2))}</div>` : ""}
        </div>`;
      $("#hiDetail", view).scrollIntoView({ behavior: "smooth", block: "start" });
      $("#hiCopyOut", view)?.addEventListener("click", () => HF.copy(run.output_text));
      $("#hiDownload", view)?.addEventListener("click", () => HF.download(`run-${run.id}.txt`, `INPUT (${run.kind} #${run.id})\n${"=".repeat(40)}\n${run.input_text}\n\nOUTPUT\n${"=".repeat(40)}\n${run.output_text}`));
    }
    $("#hiRefresh", view)?.addEventListener("click", load);
    $("#hiKind", view)?.addEventListener("change", load);
    let debounce;
    $("#hiQ", view)?.addEventListener("input", () => { clearTimeout(debounce); debounce = setTimeout(load, 350); });
    $("#hiExport", view)?.addEventListener("click", async () => {
      const data = await HF.api("/api/history/export");
      HF.download("humanforge-history.json", JSON.stringify(data, null, 2), "application/json");
    });
    $("#hiClear", view)?.addEventListener("click", async () => {
      if (!confirm("Delete all history? This cannot be undone.")) return;
      const res = await HF.api("/api/history", { method: "DELETE" });
      HF.toast(`Cleared ${res.deleted} run(s).`, "ok");
      load();
    });
    load().catch((e) => HF.toast(e.message, "error"));
  };
})();
