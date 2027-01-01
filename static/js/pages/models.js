(function () {
  const { $, $$, HF } = window;
  HF.pages.models = async (view) => {
    view.innerHTML = `<section class="card"><h2>Models & GPUs</h2><p class="muted">Checking Kaggle hardware and model processes…</p></section>`;
    let timer;
    let last = null;
    const esc = HF.esc;

    async function refresh() {
      const draft = document.getElementById('mdConfigure') ? {role:$('#mcRole',view).value, repo:$('#mcRepo',view).value, file:$('#mcFile',view).value, backend:$('#mcBackend',view).value} : null;
      last = await HF.api('/api/models');
      const d = last.gpu_diagnostics || {};
      const roles = (last.models || []).filter(m => !m.key.includes('.'));
      view.innerHTML = `
        <section class="card"><div class="card-head"><div><h2>Kaggle compute</h2><p class="muted">Hardware, downloaded weights and loaded model processes are different states.</p></div><button class="btn" id="mdRefresh" type="button">Refresh</button></div>
          <p role="status">${esc(d.message || 'GPU telemetry unavailable.')}</p>
          <div class="grid grid-2">${(d.gpus || []).map(g => `<div class="metric-tile"><strong>GPU ${g.index}: ${esc(g.name)}</strong><p>${g.memory_used_mb} / ${g.memory_total_mb} MB allocated &nbsp; ${g.utilization}% utilisation now</p></div>`).join('') || '<p class="muted">No usable NVIDIA telemetry. The app has not enabled a GPU for you.</p>'}</div>
          <p class="small">Prism CUDA backend: <strong>${last.cuda_backend_built ? 'binary exists (Load verifies CUDA and GPU offload)' : 'not built'}</strong>.</p>
          ${!last.cuda_backend_built ? '<div class="code">bash scripts/build_prism_llama.sh</div><p class="muted small">Run that inside Kaggle, not on your device. The next launch also attempts this build when GPUs are visible.</p>' : ''}
        </section>
        <section class="card" style="margin-top:var(--gap)"><h2>Checkpoint configuration</h2><p class="muted">Default humanizer: the author's verified 12B IQ2_XS-QAT file (about 3.9 GB), used by the local Humanizer app. You can choose a different checkpoint here.</p>
          <form id="mdConfigure" class="grid grid-2">
            <div class="field"><label for="mcRole">Tool</label><select id="mcRole">${roles.filter(m => !m.local && ['humanizer','paraphraser','grammar','summarizer','writer','bonsai'].includes(m.key)).map(m => `<option value="${esc(m.key)}">${esc(m.key)}</option>`).join('')}</select></div>
            <div class="field"><label for="mcBackend">Runtime</label><select id="mcBackend"><option value="llama-cpp">GGUF (Prism CUDA)</option><option value="transformers">Transformers</option></select></div>
            <div class="field"><label for="mcRepo">Hugging Face repository</label><input id="mcRepo" name="repo" placeholder="owner/model-GGUF" required autocomplete="off"></div>
            <div class="field"><label for="mcFile">Exact GGUF filename</label><input id="mcFile" name="file" placeholder="the-exact-2-bit-file.gguf" autocomplete="off"></div>
            <div class="row"><button class="btn btn-primary" type="submit">Save checkpoint</button><span class="muted small">This stores data only; it does not execute model code or invent a quantization.</span></div>
          </form>
        </section>
        <section class="card" style="margin-top:var(--gap)"><div class="card-head"><div><h2>Download and load</h2><p class="muted">One managed generative model per GPU. Loading another tool on that GPU unloads the previous tool after its active request finishes.</p></div><label class="row small"><input id="mdAllow" type="checkbox" ${last.allow_download ? 'checked' : ''}> Allow downloads on Kaggle</label></div>
          <div style="overflow:auto"><table class="table"><thead><tr><th>Tool / checkpoint</th><th>Weights</th><th>Runtime</th><th>Actions</th></tr></thead><tbody>${roles.map(m => {
            const r = m.runtime || {};
            return `<tr><td><strong>${esc(m.key)}</strong><p class="small">${esc(m.local ? 'Local fine-tuned copy (trained on this machine)' : (m.repo || 'Not configured'))}</p><span class="muted tiny">${esc(m.local ? 'data/finetuned' : (m.file || ''))}</span></td><td>${m.local ? (m.downloaded ? 'Local trained copy present' : 'Not trained yet') : (!m.configured ? 'Choose a checkpoint first' : m.downloaded ? 'Exact file present' : 'Not downloaded')}</td><td><strong>${esc(r.state || 'not_loaded')}</strong><p class="small">${esc(r.message || '')}</p>${r.gpu_offload_verified ? `<span class="pill pill-ok">GPU ${r.gpu} offload verified</span>` : ''}</td><td>${m.local ? '<span class="muted tiny">Trained locally with scripts/finetune_flan_t5_base_humanizer.py; loads on first request.</span>' : `<div class="row"><button class="btn btn-sm" data-download="${esc(m.key)}" ${!m.configured || !last.allow_download ? 'disabled' : ''}>Download</button>${m.backend === 'llama-cpp' ? `<button class="btn btn-sm" data-load="${esc(m.key)}" ${!m.downloaded || r.state === 'loading' ? 'disabled' : ''}>Load GPU</button><button class="btn btn-sm" data-unload="${esc(m.key)}">Unload</button>` : '<span class="muted tiny">Loads on first request; needs its neural runtime.</span>'}</div>`}</td></tr>`;
          }).join('')}</tbody></table></div>
          <div id="mdOperation" aria-live="polite" style="margin-top:12px"></div>
        </section>`;
      const form = $('#mdConfigure', view);
      function fill() {
        const m = roles.find(x => x.key === $('#mcRole', view).value);
        $('#mcRepo', view).value = m?.repo || '';
        $('#mcFile', view).value = m?.file || '';
        $('#mcBackend', view).value = m?.backend === 'llama-cpp' ? 'llama-cpp' : 'transformers';
      }
      fill();
      if (draft) {
        $('#mcRole',view).value = draft.role;
        $('#mcRepo',view).value = draft.repo;
        $('#mcFile',view).value = draft.file;
        $('#mcBackend',view).value = draft.backend;
      }
      $('#mcRole', view).onchange = fill;
      $('#mdRefresh', view).onclick = () => refresh().catch(e => HF.toast(e.message, 'error'));
      form.onsubmit = async e => {
        e.preventDefault();
        try {
          await HF.api(`/api/models/${$('#mcRole', view).value}/configuration`, {method:'PUT', body:{repo:$('#mcRepo', view).value, file:$('#mcFile', view).value, backend:$('#mcBackend', view).value}});
          HF.toast('Checkpoint saved. Download it, then Load GPU.', 'ok');
          await refresh();
        } catch (err) { HF.toast(err.message, 'error'); }
      };
      $('#mdAllow', view).onchange = async e => {
        await HF.api('/api/settings', {method:'PUT', body:{values:{'models.allow_download':e.target.checked}}});
        await refresh();
      };
      $$('[data-download]', view).forEach(b => b.onclick = async () => {
        try {
          const job = await HF.api('/api/models/download', {method:'POST', body:{keys:[b.dataset.download]}});
          $('#mdOperation', view).textContent = `Download ${job.id} started. Model weights are not loaded yet.`;
          watch();
        } catch (e) { HF.toast(e.message, 'error'); }
      });
      for (const action of ['load', 'unload']) $$(`[data-${action}]`, view).forEach(b => b.onclick = async () => {
        try {
          await HF.api(`/api/models/${b.dataset[action]}/${action}`, {method:'POST'});
          await refresh(); watch();
        } catch (e) { HF.toast(e.message, 'error'); }
      });
      const jobs = await HF.api('/api/models/jobs');
      $('#mdOperation', view).innerHTML = (jobs.jobs || []).slice(0, 4).map(j => `<p class="small"><strong>${esc(j.status)}</strong>: ${esc(j.message)} ${esc(j.error || '')}</p>`).join('');
    }
    function watch() {
      clearTimeout(timer);
      timer = setTimeout(async () => {
        if (!document.getElementById('mdConfigure')) return;
        try { await refresh(); } catch (e) { HF.toast(e.message, 'error'); }
        watch();
      }, 5000);
    }
    try { await refresh(); } catch (e) { view.innerHTML = `<section class="card" role="alert">Could not read model status: ${esc(e.message)}</section>`; }
  };
})();
