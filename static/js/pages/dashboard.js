(function () {
  const { $, $$, HF } = window;
  const tools = [
    ["paraphrase", "✦", "Paraphraser", "Standard, Fluency, Formal, Simple, Creative, Expand and Shorten modes with a synonym-strength slider."],
    ["humanizer", "⚔", "Humanizer Lab", "Adversarial 12B-vs-detector loop that accepts only rewrites passing the meaning floor."],
    ["detector", "◎", "AI Detector", "Overall AI probability, underlined spans and per-sentence scores for long text."],
    ["grammar", "✓", "Grammar Checker", "Spelling, agreement, articles, punctuation and repeated words with fix-all."],
    ["summarizer", "≡", "Summarizer", "Short, medium or long extractive summaries with keyword evidence."],
    ["writer", "✎", "AI Writer", "Turn a topic into a structured article in natural, academic or casual tones."],
    ["plagiarism", "⧉", "Plagiarism Checker", "Five-gram overlap against sources you paste and your own local history."],
    ["citation", "❝", "Citation Generator", "APA, MLA, Chicago, IEEE and Vancouver bibliographies in seconds."],
    ["translator", "文", "Translator", "English ↔ Spanish, French and German locally, plus text-to-speech."],
    ["studio", "▣", "Document Studio", "PDF text-box extraction on a Canva-style canvas. Set formatting aside, humanize each box, export with formatting restored."],
  ];
  HF.pages.dashboard = async (view) => {
    let health = {}, models = { models: [] }, hist = { items: [], counts: {} };
    try { health = await HF.api("/api/system"); } catch {}
    try { models = await HF.api("/api/models"); } catch {}
    try { hist = await HF.api("/api/history?limit=6"); } catch {}
    const gpus = health.gpus || [];
    const humanizerDl = models.models?.find((m) => m.key === "humanizer")?.downloaded;
    const detectorDl = models.models?.find((m) => m.key === "detector")?.downloaded;
    const totalRuns = Object.values(hist.counts || {}).reduce((a, b) => a + b, 0);
    view.innerHTML = `
      <section class="hero">
        <span class="pill pill-blue">LOCAL-FIRST · DUAL-T4 READY · NO CLOUD</span>
        <h2>Write like a human. Check like a machine. Ship locally.</h2>
        <p>HumanForge is a complete QuillBot-class studio on your machine: paraphrase, grammar, detection, summaries, citations and more — powered by an adversarial 12B Q4 humanizer fighting an AI detector, with an instant local engine whenever the weights are absent.</p>
        <div class="hero-actions">
          <a class="btn btn-primary" href="#/paraphrase">Start paraphrasing</a>
          <a class="btn" href="#/humanizer" style="background:rgba(255,255,255,.12);color:white;border-color:rgba(255,255,255,.4)">Open Humanizer Lab</a>
          <button class="btn" id="dashSetup" type="button" style="background:rgba(255,255,255,.12);color:white;border-color:rgba(255,255,255,.4)">Setup wizard</button>
        </div>
      </section>

      <section class="grid grid-4" style="margin-top:var(--gap)" aria-label="Status">
        <div class="card"><div class="stat-label" data-tip-title="Engine mode" data-tip="Auto uses the 12B Q4 neural models when downloaded and falls back to the local demo engine. Mock forces the local engine. Real requires weights.">Engine</div><div class="stat-num" style="font-size:22px;margin-top:8px">${HF.esc(health.engine_mode || "auto")}</div><p class="muted small">Humanizer: ${humanizerDl ? "12B Q4 downloaded" : "local demo"}<br>Detector: ${detectorDl ? "classifier downloaded" : "local heuristics"}</p></div>
        <div class="card"><div class="stat-label">GPUs detected</div><div class="stat-num" style="margin-top:8px">${gpus.length}</div><p class="muted small">${gpus.length ? gpus.map((g) => `${HF.esc(g.name)} · ${Math.round(g.memory_free_mb / 1024)} GB free`).join("<br>") : "CPU mode — every tool still works."}</p></div>
        <div class="card"><div class="stat-label">Runs in history</div><div class="stat-num" style="margin-top:8px">${totalRuns}</div><p class="muted small">Stored in local SQLite. Export anytime.</p></div>
        <div class="card"><div class="stat-label">Privacy</div><div class="stat-num" style="font-size:22px;margin-top:8px">100% local</div><p class="muted small">No account. No telemetry. Text stays on this machine.</p></div>
      </section>

      <div class="space-between" style="margin:26px 0 12px"><h2 style="margin:0">Writing tools</h2><span class="muted small">Kaggle-clean navigation · QuillBot-style editors · deep settings</span></div>
      <section class="grid tool-grid">
        ${tools.map(([route, icon, title, desc]) => `<a class="card tool-card" href="#/${route}"><div class="tool-ico">${icon}</div><h3>${title}</h3><p>${desc}</p><span class="pill pill-blue" style="margin-top:10px">Open tool →</span></a>`).join("")}
      </section>

      <section class="grid grid-2" style="margin-top:var(--gap)">
        <div class="card">
          <div class="card-head"><div><h3>How the GAN loop thinks</h3><p class="muted small" style="margin:0">Generator proposes. Discriminator attacks. Meaning judge vetoes.</p></div><a class="btn btn-sm" href="#/docs">Architecture</a></div>
          <div class="arch" style="margin-top:8px">
            <div class="arch-box"><strong>12B Q4 Humanizer</strong><p class="muted small">Generator<br>GPU 0 · NF4 · 128k ctx</p></div><div class="arch-arrow">→</div>
            <div class="arch-box"><strong>AI Detector</strong><p class="muted small">Discriminator<br>GPU 1 · spans + score</p></div><div class="arch-arrow">→</div>
            <div class="arch-box"><strong>Meaning Guard</strong><p class="muted small">Judge<br>entities · numbers · facts</p></div>
          </div>
          <p class="muted small">A rewrite is accepted only if reward improves <em>and</em> meaning stays above your floor. Rejected rounds are shown, never hidden.</p>
        </div>
        <div class="card">
          <div class="card-head"><div><h3>Recent runs</h3><p class="muted small" style="margin:0">From your local history database</p></div><a class="btn btn-sm" href="#/history">View all</a></div>
          ${hist.items?.length ? `<div class="timeline">${hist.items.slice(0, 4).map((r) => `<div class="timeline-item"><div class="tl-dot">${HF.esc(r.kind.slice(0, 2).toUpperCase())}</div><div><strong>${HF.esc(r.title)}</strong><div class="muted small">${HF.esc(r.kind)} · ${HF.esc(r.created_at.replace("T", " ").slice(0, 16))}</div></div></div>`).join("")}</div>` : `<p class="muted">No runs yet. Paraphrase something or run the GAN lab and it will appear here.</p><a class="btn btn-primary" href="#/paraphrase">Try the paraphraser</a>`}
        </div>
      </section>`;
    $("#dashSetup")?.addEventListener("click", () => HF.openSetupWizard());
  };
})();
