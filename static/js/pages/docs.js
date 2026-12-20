(function () {
  const { $, HF } = window;
  HF.pages.docs = async (view) => {
    view.innerHTML = `
      <section class="card">
        <h2>Guide &amp; architecture</h2>
        <p class="muted">HumanForge is a local-first writing studio: a QuillBot-class toolset wrapped around an adversarial humanizer. This page explains the system, how to scale it to dual T4 GPUs, and every workflow.</p>
        <div class="arch" style="margin:18px 0">
          <div class="arch-box"><strong style="color:var(--blue)">Generator</strong><h3>Mistral Nemo 12B · Q4 NF4</h3><p class="muted small">Paraphrases ultra-long text in sentence-aligned chunks with carried-over context. Facts, names, numbers and code are protected.</p><span class="pill pill-blue">GPU 0 · ~7.6 GB VRAM</span></div>
          <div class="arch-arrow">⇄</div>
          <div class="arch-box"><strong style="color:var(--violet)">Discriminator</strong><h3>DeBERTa AI Detector</h3><p class="muted small">Slides over long text, returns calibrated AI probabilities per sentence and merges them into underlined spans.</p><span class="pill pill-warn">GPU 1 · ~0.9 GB</span></div>
          <div class="arch-arrow">→</div>
          <div class="arch-box"><strong style="color:var(--green)">Judge</strong><h3>Meaning Guard</h3><p class="muted small">Token similarity + protected-entity recall. Candidates below your floor are rejected, however human they sound.</p><span class="pill pill-ok">CPU · instant</span></div>
        </div>
        <p class="muted small">This is inference-time adversarial search (a GAN-style loop at deployment), not a jointly-trained neural GAN. That is deliberate: rewards are explicit, rounds are auditable, and no training run can silently remove the meaning guard.</p>
      </section>

      <section class="grid grid-2" style="margin-top:var(--gap)">
        <div class="card"><h3>Run it (any machine)</h3>
          <div class="code">git clone https://github.com/Aadhavan-Pachauri/humanforge-studio.git
cd humanforge-studio
./run.sh                  # setup + launch demo-capable server
./run.sh --download-models  # + neural runtime &amp; weights (~25 GB)
./run.sh --help             # all flags</div>
          <p class="muted small">The server binds to <span class="kbd">127.0.0.1:8787</span> by default. Copy <span class="kbd">.env.example</span> to <span class="kbd">.env</span> for persistent configuration (HF_TOKEN for gated models, GPU mode, engine mode).</p></div>
        <div class="card"><h3>Scale to two T4s (Kaggle / cloud)</h3>
          <div class="code">HUMANFORGE_GPU_MODE=dedicated ./run.sh   # gen GPU0, disc GPU1
HUMANFORGE_GPU_MODE=split ./run.sh       # shard 12B across both
HF_TOKEN=hf_xxx ./run.sh --download-models</div>
          <p class="muted small">T4s lack native bf16, so the loader uses fp16 compute with NF4 weights. <span class="kbd">nvidia-smi</span> memory shows up live on the Models page. Long documents stream chunk-by-chunk over SSE so the UI never freezes.</p></div>
        <div class="card"><h3>Tool map</h3>
          <div class="table" style="border:0"><table class="table">
            <tr><td><strong>Paraphraser</strong></td><td class="muted">7 modes, synonym strength, streamed output, changed-word highlighting.</td></tr>
            <tr><td><strong>Humanizer Lab</strong></td><td class="muted">GAN rounds with before/after gauges, meaning score, span underlines, round timeline.</td></tr>
            <tr><td><strong>AI Detector</strong></td><td class="muted">Overall %, verdict, span highlighting, sentence table, top tells.</td></tr>
            <tr><td><strong>Grammar</strong></td><td class="muted">Score, categorised issues, click-to-fix, corrected text.</td></tr>
            <tr><td><strong>Summarizer</strong></td><td class="muted">Short/medium/long, bullets, keywords, sentence evidence.</td></tr>
            <tr><td><strong>AI Writer</strong></td><td class="muted">Topic → structured draft (intro/analysis/implications/conclusion).</td></tr>
            <tr><td><strong>Plagiarism</strong></td><td class="muted">5-gram overlap vs supplied sources + local history corpus.</td></tr>
            <tr><td><strong>Citations</strong></td><td class="muted">APA / MLA / Chicago / IEEE / Vancouver + bibliography builder.</td></tr>
            <tr><td><strong>Translator</strong></td><td class="muted">EN↔ES/FR/DE dictionary with coverage honesty + speech.</td></tr>
          </table></div></div>
        <div class="card"><h3>Settings tooltips (try it)</h3>
          <p class="muted">Every control in Settings — and most controls across the app — explains itself after the pointer rests for <strong>3 seconds</strong> (configurable 0.5–6 s under Interface → Tooltip delay). Keyboard focus shows help in ~0.45 s for accessibility. Dotted-underlined labels are hoverable everywhere.</p>
          <div class="row" style="margin-top:12px"><span data-tip-title="This is a tooltip" data-tip="You hovered this chip for the configured delay. The same system powers all 25+ settings explanations." class="chip" tabindex="0">Hover me for 3s…</span><a class="btn btn-sm btn-primary" href="#/settings">Open Settings</a></div>
          <h3 style="margin-top:20px">Honest limits</h3>
          <ul class="muted small">
            <li>The demo engine is a transparent heuristic generator/detector — great for trying the product, not a claim of undetectability.</li>
            <li>Download the 12B Q4 models for neural paraphrasing and calibrated detection.</li>
            <li>Detector scores are evidence, not proof of authorship. Never use them alone for high-stakes decisions.</li>
            <li>Dictionary translation covers common vocabulary; neural weights unlock full-document translation quality.</li>
          </ul></div>
      </section>

      <section class="card" style="margin-top:var(--gap)"><h3>Keyboard &amp; workflow shortcuts</h3>
        <div class="grid grid-3">
          <div><span class="kbd">Tab</span> <span class="muted">move through controls (tooltips appear faster)</span></div>
          <div><span class="kbd">Esc</span> <span class="muted">dismiss tooltip / wizard</span></div>
          <div><span class="kbd">⌕</span> <span class="muted">top-bar search jumps to any tool</span></div>
          <div><span class="kbd">Import</span> <span class="muted">sidebar button loads .txt/.md into the open editor</span></div>
          <div><span class="kbd">Send to…</span> <span class="muted">chain tools: paraphrase → detector → humanizer</span></div>
          <div><span class="kbd">History</span> <span class="muted">every run restorable and exportable as JSON</span></div>
        </div></section>`;
    HF.refreshSystem?.();
  };
})();
