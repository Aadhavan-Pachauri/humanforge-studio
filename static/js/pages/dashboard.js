(function () {
  const { HF } = window;
  HF.pages.dashboard = async view => {
    const sys = await HF.api('/api/system');
    const gpus = sys.gpus || [];
    const rows = [
      ['paraphrase', 'Paraphrase', 'Substantially recast wording and sentence structure.'],
      ['humanizer', 'Humanize', 'Keep the passage recognisable with selective edits. Requires your specialised model.'],
      ['grammar', 'Check grammar', 'Find errors with explanations and corrections.'],
      ['summarizer', 'Summarize', 'Reduce a document to its essential points.'],
      ['writer', 'Write & revise', 'Draft or improve existing writing with the writer model.'],
      ['detector', 'AI detector', 'Review model estimates, not a proof of authorship.'],
      ['citation', 'Citations', 'Look up DOI metadata and format a bibliography.'],
      ['plagiarism', 'Source similarity', 'Compare text or opt into online scholarly search.'],
      ['translator', 'Translate', 'Use the configured translation runtime.'],
    ];
    view.innerHTML = `
      <section style="margin:0 0 24px"><h2 style="font-size:30px;margin:0 0 8px;font-weight:600">Writing workspace</h2><p class="muted" style="max-width:650px">Choose a writing tool or open the full design editor. Computation and saved documents stay in your Kaggle session.</p>
        <div class="row"><a class="btn btn-primary" href="/editor">Open design editor</a><a class="btn" href="#/studio">Upload a PDF</a><a class="btn" href="#/models">Models & GPUs</a></div>
      </section>
      <section class="card" style="margin-bottom:20px"><div class="space-between"><strong>Kaggle runtime</strong><span class="pill">${gpus.length} GPU visible</span></div><p class="muted small">${HF.esc(sys.gpu_diagnostics?.message || '')}</p><p class="small">A visible GPU is not a loaded model. <a href="#/models" style="text-decoration:underline">Check model load state</a> before running a tool.</p></section>
      <section class="grid grid-2">${rows.map(([route,title,description]) => `<a class="card tool-card" href="#/${route}"><h3>${title}</h3><p>${description}</p></a>`).join('')}</section>`;
  };
})();
