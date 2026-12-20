(function () {
  const { $, $$, HF } = window;
  const langs = { en: "English", es: "Spanish", fr: "French", de: "German" };
  HF.pages.translator = async (view) => {
    view.innerHTML = `
      <section class="card">
        <div class="card-head"><div><h2>Translator</h2><p class="muted" style="margin:0">Local dictionary translation for everyday text. Numbers, names and punctuation are preserved; coverage is reported honestly.</p></div><span class="pill pill-blue">EN · ES · FR · DE</span></div>
        <div class="row" style="margin-bottom:14px">
          <select id="trFrom" aria-label="Source language">${Object.entries(langs).map(([k, v]) => `<option value="${k}" ${k === "en" ? "selected" : ""}>${v}</option>`).join("")}</select>
          <button class="btn btn-sm btn-ghost" id="trSwap" type="button" data-tip-title="Swap languages" data-tip="Swap source and target, and move the current translation back into the source box.">⇄ Swap</button>
          <select id="trTo" aria-label="Target language">${Object.entries(langs).map(([k, v]) => `<option value="${k}" ${k === "es" ? "selected" : ""}>${v}</option>`).join("")}</select>
          <span class="pill pill-warn" id="trCoverage" hidden></span>
        </div>
        <div class="editor-shell">
          <div class="editor-pane"><div class="pane-head"><h3>Source</h3><span class="word-count" id="trInCount">0 words</span></div>
            <textarea id="trIn" data-words-for="trInCount" placeholder="Hello! Thank you. The student and the teacher are at school today. People need water and good books."></textarea></div>
          <div class="swap-col">文</div>
          <div class="editor-pane"><div class="pane-head"><h3>Translation</h3><span class="word-count" id="trMeta">—</span></div>
            <div class="output-pane" id="trOut"><span class="muted">Translation appears here. Unrecognised words are kept as-is and counted in coverage.</span></div>
            <div class="row" style="margin-top:10px"><button class="btn btn-sm btn-ghost" id="trCopy" type="button">Copy</button><button class="btn btn-sm btn-ghost" id="trSpeak" type="button">Listen 🔊</button></div></div>
        </div>
        <div class="row" style="margin-top:16px;justify-content:space-between"><p class="muted small" style="margin:0" id="trNote">Full-document neural translation arrives with the downloadable models; this dictionary covers common vocabulary instantly.</p><button class="btn btn-primary" id="trRun" type="button" style="padding:12px 22px">Translate 文</button></div>
      </section>
      <section class="grid grid-3" style="margin-top:var(--gap)">
        ${[["Hello, thank you for your help today.", "Greeting + thanks"], ["The teacher and the student are at school.", "People & places"], ["Good books help people learn. Water is important.", "Everyday sentences"]].map(([t, label]) => `<button class="card tool-card" type="button" data-sample="${HF.esc(t)}" style="text-align:left"><h3>${HF.esc(label)}</h3><p>${HF.esc(t)}</p></button>`).join("")}
      </section>`;
    HF.bindWordCounts(view);
    const input = $("#trIn", view);
    $$("[data-sample]", view).forEach((b) => b.addEventListener("click", () => { input.value = b.dataset.sample; input.dispatchEvent(new Event("input")); }));
    window.addEventListener("hf:import", (e) => { if (document.getElementById("trIn")) { input.value = e.detail.text; input.dispatchEvent(new Event("input")); } });
    $("#trSwap", view)?.addEventListener("click", () => {
      const from = $("#trFrom", view), to = $("#trTo", view);
      [from.value, to.value] = [to.value, from.value];
      const current = $("#trOut", view).innerText;
      if (current && !current.startsWith("Translation appears")) input.value = current;
      input.dispatchEvent(new Event("input"));
    });
    $("#trRun", view)?.addEventListener("click", async (ev) => {
      const text = input.value.trim();
      if (!text) { HF.toast("Type or import text first."); return; }
      HF.setLoading(ev.currentTarget, true, "Translating…");
      try {
        const res = await HF.api("/api/translate", { method: "POST", body: { text, source: $("#trFrom", view).value, target: $("#trTo", view).value } });
        HF.state.translation = res.translation;
        $("#trOut", view).innerHTML = HF.esc(res.translation);
        $("#trMeta", view).textContent = `${langs[res.source]} → ${langs[res.target]} · ${HF.words(res.translation)} words`;
        const cov = $("#trCoverage", view);
        cov.hidden = false;
        cov.textContent = `${Math.round(res.coverage * 100)}% dictionary coverage`;
        cov.className = `pill ${res.coverage >= 0.6 ? "pill-ok" : res.coverage > 0 ? "pill-warn" : "pill-bad"}`;
        $("#trNote", view).textContent = res.note;
      } catch (e) { HF.toast(e.message, "error"); }
      finally { HF.setLoading(ev.currentTarget, false); }
    });
    $("#trCopy", view)?.addEventListener("click", () => HF.copy(HF.state.translation || $("#trOut", view).innerText));
    $("#trSpeak", view)?.addEventListener("click", () => HF.speak(HF.state.translation || input.value));
  };
})();
