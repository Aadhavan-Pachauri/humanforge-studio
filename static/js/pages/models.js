(function () {
  const { $, $$, HF } = window;
  HF.pages.models = async (view) => {
    let data = { models: [], gpus: [], allow_download: false, cache_dir: "" };
    try { data = await HF.api("/api/models"); } catch {}
    const gpuMode = HF.settings?.values?.["models.gpu_mode"] || "dedicated";
    view.innerHTML = `
      <section class="grid grid-4">
        <div class="card metric-tile"><div class="stat-label">GPUs detected</div><div class="v">${data.gpus?.length || 0}</div><p class="muted small">${data.gpus?.length ? data.gpus.map((g) => `${HF.esc(g.name)} · ${Math.round(g.memory_free_mb / 1024)} GB free`).join("<br>") : "CPU mode. Neural models need an NVIDIA GPU (or Apple Silicon MPS). "}</p></div>
        <div class="card metric-tile"><div class="stat-label">GPU allocation</div><div class="v" style="font-size:18px">${HF.esc(gpuMode)}</div><p class="muted small">${gpuMode === "split" ? "Humanizer sharded across both T4s" : "Generator GPU 0 · Discriminator GPU 1"}</p></div>
        <div class="card metric-tile"><div class="stat-label">Humanizer Q4 VRAM</div><div class="v">~7.6 GB</div><p class="muted small">12.2B params · NF4 double-quant · fp16 compute</p></div>
        <div class="card metric-tile"><div class="stat-label">Cache location</div><p class="muted small" style="word-break:break-all;margin-top:6px">${HF.esc(data.cache_dir || "data/models")}</p><p class="muted small">Downloads ${data.allow_download ? '<span class="pill pill-ok">enabled</span>' : '<span class="pill pill-warn">in-app disabled</span>'}</p></div>
      </section>

      <section class="card" style="margin-top:var(--gap)">
        <div class="card-head"><div><h2>Model registry</h2><p class="muted" style="margin:0">Weights are never committed to Git. Download on demand — resumable, cached locally.</p></div>
          <label class="row muted small" data-tip-title="Allow in-app downloads" data-tip="Lets this page fetch weights while the server runs. You can also pre-download with ./run.sh --download-models."> <span class="toggle"><input type="checkbox" id="mdAllow" ${data.allow_download ? "checked" : ""}><span class="toggle-track"></span></span> Allow in-app downloads</label></div>
        <div style="overflow:auto"><table class="table"><thead><tr><th></th><th>Model</th><th>Role</th><th>Params</th><th>Quant</th><th>Download</th><th>VRAM</th><th>Status</th></tr></thead><tbody>
          ${(data.models || []).map((m) => `<tr>
            <td><input type="checkbox" data-model-key="${HF.esc(m.key)}" ${m.downloaded ? "disabled checked" : ""} aria-label="Select ${HF.esc(m.name)}"></td>
            <td><strong>${HF.esc(m.name)}</strong><div class="muted tiny">${HF.esc(m.repo)}${m.license ? ` · ${HF.esc(m.license)}` : ""}</div>${m.notes ? `<div class="muted tiny" style="max-width:520px">${HF.esc(m.notes)}</div>` : ""}</td>
            <td><span class="pill ${m.role === "generator" ? "pill-blue" : "pill-warn"}">${HF.esc(m.role)}</span></td>
            <td>${m.params_b ? `${m.params_b}B` : "—"}</td><td>${HF.esc(m.quantization || "—")}</td>
            <td>${m.download_gb ? `~${m.download_gb} GB` : "—"}</td><td>${m.size_gb ? `~${m.size_gb} GB` : "—"}</td>
            <td>${m.downloaded ? '<span class="pill pill-ok">downloaded ✓</span>' : '<span class="pill pill-warn">not downloaded</span>'}</td></tr>`).join("")}
        </tbody></table></div>
        <div class="row" style="margin-top:14px;justify-content:space-between;flex-wrap:wrap">
          <span class="muted small">CLI equivalent: <span class="kbd">./run.sh --download-models</span> (humanizer + detector) or pass keys to <span class="kbd">scripts/download_models.py</span>.</span>
          <button class="btn btn-primary" id="mdDownload" type="button">Download selected ⬇</button>
        </div>
        <div id="mdJob" style="margin-top:14px"></div>
      </section>

      <section class="grid grid-2" style="margin-top:var(--gap)">
        <div class="card"><h3>Dual-T4 deployment notes</h3>
          <div id="mdMemoryPlan" class="muted small">Loading memory plan…</div>
          <div class="code">nvidia-smi --query-gpu=index,name,memory.total --format=csv
# Two T4s (16 GB each) look like:
# 0, Tesla T4, 15360 MiB
# 1, Tesla T4, 15360 MiB

./run.sh --download-models   # ~25 GB, resumable
./run.sh --port 8787         # binds 127.0.0.1 by default</div>
          <p class="muted small">Dedicated mode parks the generator on GPU 0 and discriminator on GPU 1 so the GAN loop never swaps. Split mode shards the 12B across both for long-context documents. T4s have no native bf16, so compute runs in fp16 with NF4 weights.</p></div>
        <div class="card"><h3>Download jobs</h3><div id="mdJobs"><p class="muted">No jobs yet this session.</p></div></div>
      </section>`;
    $("#mdAllow", view)?.addEventListener("change", async (e) => {
      try {
        const res = await HF.api("/api/settings", { method: "PUT", body: { values: { "models.allow_download": e.target.checked } } });
        HF.settings.values = res.values;
        HF.toast(e.target.checked ? "In-app downloads enabled." : "In-app downloads disabled.", "ok");
      } catch (err) { HF.toast(err.message, "error"); }
    });
    async function pollJob(id) {
      const box = $("#mdJob", view);
      const timer = setInterval(async () => {
        try {
          const job = await HF.api(`/api/models/jobs/${id}`);
          const done = ["completed", "failed"].includes(job.status);
          box.innerHTML = `<div class="progress"><div style="width:${done ? 100 : 55}%"></div></div><p class="muted small" style="margin-top:8px"><strong>${HF.esc(job.status)}</strong> — ${HF.esc(job.message || "")} ${job.error ? `<span style="color:var(--red)">${HF.esc(job.error)}</span>` : ""}</p>`;
          if (done) {
            clearInterval(timer);
            HF.toast(job.status === "completed" ? "Models downloaded. Restart the server to engage neural mode." : "Download failed — see the error above.", job.status === "completed" ? "ok" : "error");
            setTimeout(() => location.reload(), job.status === "completed" ? 1200 : 0);
          }
        } catch { clearInterval(timer); }
      }, 2500);
    }
    $("#mdDownload", view)?.addEventListener("click", async (ev) => {
      const keys = $$("[data-model-key]:checked", view).map((c) => c.dataset.modelKey).filter(Boolean);
      // include unchecked-but-not-downloaded none: only explicit selections
      const selected = $$("[data-model-key]", view).filter((c) => c.checked && !c.disabled).map((c) => c.dataset.modelKey);
      const useKeys = selected.length ? selected : keys.filter((k) => !data.models.find((m) => m.key === k)?.downloaded);
      if (!useKeys.length) { HF.toast("Select at least one model to download."); return; }
      HF.setLoading(ev.currentTarget, true, "Starting download…");
      try {
        const job = await HF.api("/api/models/download", { method: "POST", body: { keys: useKeys } });
        HF.toast(`Download job ${job.id} started.`, "ok");
        pollJob(job.id);
      } catch (e) { HF.toast(e.message + (e.hint ? ` — ${e.hint}` : ""), "error"); }
      finally { HF.setLoading(ev.currentTarget, false); }
    });
    try {
      const sys = await HF.api("/api/system");
      const plan = sys.memory_plan;
      const tools = sys.readiness?.tools || {};
      const planEl = $("#mdMemoryPlan", view);
      if (planEl && plan) {
        planEl.innerHTML = `
          <p><strong>Memory plan (${HF.esc(plan.gpu_mode)})</strong> · CPU RAM cap ${plan.cpu_ram_cap_gib} GiB · offload: <span class="kbd">${HF.esc(plan.offload_folder)}</span></p>
          ${plan.allocations.map((a) => `<div class="space-between" style="padding:6px 0;border-bottom:1px solid var(--line)"><span>GPU ${a.gpu} — ${HF.esc(a.model)}</span><span class="pill pill-blue">${a.budget_gib} GiB · ${HF.esc(a.role)}</span></div>`).join("")}
          <div class="stat-label" style="margin:14px 0 6px">Dedicated per-tool models</div>
          <div class="chip-row">${Object.entries(tools).map(([k, v]) => `<span class="chip" data-tip-title="${HF.esc(k)} model" data-tip="${HF.esc(v.repo || "")} — ${v.downloaded ? "downloaded, neural engine engaged" : "not downloaded; local engine in use"}">${HF.esc(k)}: ${v.downloaded ? "ready ✓" : "local"}</span>`).join("")}</div>
          <ul class="muted tiny" style="margin:10px 0 0">${plan.notes.map((n) => `<li>${HF.esc(n)}</li>`).join("")}</ul>`;
      } else if (planEl) {
        planEl.textContent = "Memory plan unavailable.";
      }
    } catch {}
    try {
      const jobs = await HF.api("/api/models/jobs");
      if (jobs.jobs?.length) {
        $("#mdJobs", view).innerHTML = jobs.jobs.map((j) => `<div class="issue-card"><div class="space-between"><strong>${HF.esc(j.id)}</strong><span class="pill ${j.status === "completed" ? "pill-ok" : j.status === "failed" ? "pill-bad" : "pill-warn"}">${HF.esc(j.status)}</span></div><p class="muted small" style="margin:6px 0">${HF.esc((j.repos || []).join(", "))}</p><p class="muted small">${HF.esc(j.message || "")} ${j.error ? HF.esc(j.error) : ""}</p></div>`).join("");
      }
    } catch {}
  };
})();
