(function () {
  const { $, HF } = window;
  HF.pages.clever = async (view) => {
    const esc = HF.esc;
    let info = { configured: false, embed_url: "", api_status: "" };
    try { info = await HF.api("/api/integrations/clever"); } catch {}
    view.innerHTML = `
      <section class="card">
        <div class="card-head"><div><h2>Clever AI Humanizer widget</h2>
          <p class="muted" style="margin:0">Clever AI allows its embeddable AI Humanizer widget on sites you control. Create a free widget in your Clever account, then paste its <strong>iframe</strong> snippet or URL here. Clever's public API is not open yet (waitlist).</p></div>
          <span class="pill ${info.configured ? "pill-ok" : "pill-warn"}" id="clvPill">${info.configured ? "Widget configured" : "Not configured"}</span></div>
        <div class="grid grid-2">
          <div>
            <div class="code">1. Create a free Clever account at cleverhumanizer.ai/register and add your site.
2. Create an "AI Humanizer" widget and copy the IFRAME snippet (not the script version).
3. Paste the iframe snippet or its https URL below and click Save widget.
4. Use the embedded widget below manually, then copy the humanized text back into HumanForge if you want to check it with our Detector or run further edits.</div>
            <div class="field"><label for="clvUrl">Clever widget iframe snippet or URL</label>
              <textarea id="clvUrl" rows="3" placeholder='&lt;iframe src="https://cleverhumanizer.ai/..." ...&gt;&lt;/iframe&gt;'></textarea></div>
            <div class="row"><button class="btn btn-primary" id="clvSave" type="button">Save widget</button><button class="btn btn-ghost" id="clvClear" type="button">Remove</button><span id="clvMsg" class="muted small" role="status"></span></div>
            <p class="muted small">Only https URLs on cleverhumanizer.ai are accepted and saved locally in <code>data/integrations.json</code>. HumanForge renders the widget in its own frame for manual use — it does not automate the widget, read inside the frame, or send your text to Clever automatically. Keep Clever's “Powered by Clever” branding visible as their widget terms require.</p>
            <p class="small"><a href="https://cleverhumanizer.ai" target="_blank" rel="noopener">Open Clever AI Humanizer</a> · <a href="https://cleverhumanizer.ai/paraphrase-tool" target="_blank" rel="noopener">Clever AI Paraphraser</a> · <a href="https://cleverhumanizer.ai/register" target="_blank" rel="noopener">Create a widget</a> · <a href="https://cleverhumanizer.ai/contact-us?topic=API&amp;support_entry=api_waitlist" target="_blank" rel="noopener">Join the API waitlist</a></p>
          </div>
          <div class="card"><h3>When Clever opens the API</h3>
            <p class="muted small">Clever's API page lists <code>POST /v1/detect</code> and <code>POST /v1/humanize</code> as “coming soon”. Once you have an official API key, connect it as your own endpoint (<code>HUMANFORGE_HUMANIZER_URL</code> or <a href="#/models">Models &amp; GPUs</a> → My endpoint) instead of scripting the widget.</p>
            <p class="muted small">${esc(info.api_status || "")}</p>
            <p class="muted small">Prefer no third party? Use the <a href="#/humanizer">local Humanizer Lab</a> — the custom SFT T5-base copy runs entirely on this Mac.</p></div>
        </div>
      </section>
      <section id="clvEmbed" style="margin-top:var(--gap)"></section>`;

    const area = $("#clvUrl", view);
    const pill = $("#clvPill", view);
    const msg = $("#clvMsg", view);

    function drawEmbed(url) {
      const root = $("#clvEmbed", view);
      if (!url) {
        root.innerHTML = `<div class="card"><p class="muted" style="margin:0">No Clever widget saved yet. Paste your iframe URL above, or open Clever AI with the links on the left.</p></div>`;
        return;
      }
      root.innerHTML = `<div class="card"><div class="card-head"><div><h3>Clever widget</h3>
          <p class="muted small" style="margin:0">Third-party content loaded from cleverhumanizer.ai inside its own frame. Use it manually; copy the result back into HumanForge when you want to check or edit it further.</p></div>
          <a class="btn btn-sm btn-ghost" href="${esc(url)}" target="_blank" rel="noopener">Open in new tab</a></div>
        <iframe id="clvFrame" src="${esc(url)}" title="Clever AI Humanizer widget" loading="lazy" allow="clipboard-read; clipboard-write" referrerpolicy="no-referrer-when-downgrade" style="width:100%;min-height:860px;border:1px solid var(--line);border-radius:14px;background:#fff"></iframe></div>`;
    }

    async function save(url) {
      msg.textContent = "Saving…";
      try {
        const next = await HF.api("/api/integrations/clever", { method: "PUT", body: { url } });
        info = next;
        pill.textContent = next.configured ? "Widget configured" : "Not configured";
        pill.className = `pill ${next.configured ? "pill-ok" : "pill-warn"}`;
        area.value = next.embed_url || "";
        msg.textContent = next.configured ? "Saved. Widget ready below." : "Removed.";
        drawEmbed(next.embed_url || "");
      } catch (error) {
        msg.textContent = error.message || "Could not save the widget URL.";
        HF.toast(msg.textContent, "error");
      }
    }

    area.value = info.embed_url || "";
    $("#clvSave", view).onclick = () => save(area.value);
    $("#clvClear", view).onclick = () => save("");
    drawEmbed(info.embed_url || "");
  };
})();
