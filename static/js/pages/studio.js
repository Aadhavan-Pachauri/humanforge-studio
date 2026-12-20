(function () {
  const { $, $$, HF } = window;
  const DEMO_TEXT = "Moreover, it is important to note that this robust report delves into a rich tapestry of findings.\n\nFurthermore, the paradigm leverages cutting-edge methods to foster seamless synergy across teams.\n\nIt is worth noting that transformative outcomes underscore the pivotal role of careful collaboration.";

  HF.pages.studio = async (view) => {
    const vals = HF.settings?.values || {};
    let doc = HF.state.studioDoc || null;
    let selectedId = doc ? doc.pages?.[0]?.boxes?.[0]?.id : null;
    let zoom = 100;

    view.innerHTML = `
      <style>
        .studio-layout{display:grid;grid-template-columns:300px minmax(0,1fr) 320px;gap:var(--gap);align-items:start}
        .studio-canvas-wrap{background:repeating-conic-gradient(var(--panel3) 0% 25%, var(--panel2) 0% 50%) 0 0/22px 22px;border:1px solid var(--line);border-radius:14px;padding:22px;overflow:auto}
        .sheet{position:relative;background:#fffdf8;color:#191510;border-radius:6px;box-shadow:0 18px 50px rgba(0,0,0,.35);margin:0 auto;container-type:inline-size}
        .sheet-box{position:absolute;overflow:hidden;cursor:pointer;border:1.5px solid transparent;border-radius:3px;padding:1px}
        .sheet-box:hover{border-color:#c2622a}
        .sheet-box.selected{border-color:#c2622a;background:rgba(255,122,69,.10)}
        .sheet-box.locked-style{box-shadow:inset 0 0 0 1px rgba(120,90,40,.35)}
        .sheet-box .hb{position:absolute;top:-9px;right:-9px;background:#c2622a;color:#fff;font-size:9px;font-weight:800;border-radius:99px;padding:2px 6px}
        .style-row{display:flex;align-items:center;gap:10px;padding:10px;border:1px solid var(--line);border-radius:11px;background:var(--panel2);margin-bottom:8px}
        .box-row{display:block;width:100%;text-align:left;padding:9px 11px;border:1px solid var(--line);border-radius:10px;background:var(--panel2);color:var(--muted);margin-bottom:6px;cursor:pointer;font-size:12.5px}
        .box-row.active{border-color:var(--blue);color:var(--text)}
        @media(max-width:1100px){.studio-layout{grid-template-columns:1fr}}
      </style>
      <section class="card">
        <div class="card-head"><div><h2>Document Studio</h2><p class="muted" style="margin:0">Review extracted PDF text, edit individual lines and export where the original layout can be preserved safely.</p><p class="muted small">Complex layouts, embedded fonts, rotated or mixed-style text, scanned pages and longer rewrites may require manual editing. Your original PDF is retained.</p></div><span class="pill pill-warn">PDF PREVIEW</span></div>
        <div class="row" style="gap:10px">
          <input id="stFile" type="file" accept=".pdf,.txt,.md" class="sr-only" aria-label="Upload PDF or text file">
          <button class="btn btn-primary" id="stUploadBtn" type="button">Upload PDF / document ⬆</button>
          <button class="btn btn-ghost" id="stDemo" type="button">Try demo document</button>
          <select id="stDocPicker" aria-label="Open existing document" style="min-width:220px"></select>
          <select id="stModel" aria-label="Humanizer model" data-tip-title="Humanizer model" data-tip="Choose the 12B checkpoint, your configured endpoint, Bonsai, or automatic selection."><option value="auto">Auto model</option><option value="12b">12B Q4</option><option value="configured">My endpoint</option><option value="bonsai">Bonsai 8B</option></select>
          <span class="segmented" role="group" aria-label="Zoom">${[75, 100, 125].map((z) => `<button type="button" data-zoom="${z}" class="${z === 100 ? "active" : ""}">${z}%</button>`).join("")}</span>
        </div>
        <div class="progress" id="stProgress" hidden style="margin-top:14px"><div style="width:60%"></div></div>
      </section>
      <section class="studio-layout" style="margin-top:var(--gap)">
        <div class="card" style="padding:14px">
          <h3 style="margin-bottom:4px">Formatting vault</h3>
          <p class="muted tiny">Distinct styles found in your document, set aside. Lock a style and its boxes are excluded from humanizing.</p>
          <div id="stStyles"></div>
          <h3 style="margin:16px 0 4px">Text boxes</h3>
          <p class="muted tiny" id="stBoxHint">Click a box on the canvas or in this list.</p>
          <div id="stBoxes" style="max-height:340px;overflow:auto"></div>
          <button class="btn btn-block" id="stAddBox" type="button" style="margin-top:10px">+ Add text box</button>
        </div>
        <div>
          <div class="studio-canvas-wrap" id="stCanvasWrap"><div id="stCanvas"></div></div>
          <div class="row" style="margin-top:12px;justify-content:space-between;flex-wrap:wrap">
            <span class="muted small" id="stMeta">No document loaded.</span>
            <div class="row">
              <button class="btn btn-violet" id="stHumanizeAll" type="button">Humanize all boxes ⚔</button>
              <button class="btn" id="stExportPdf" type="button">Export PDF</button>
              <button class="btn btn-ghost" id="stExportTxt" type="button">Export TXT</button>
            </div>
          </div>
        </div>
        <div class="card" id="stInspector" style="padding:14px"><p class="muted small">Select a text box to edit its words and formatting. Humanizing changes words only; position, size, font, color and weight stay put.</p></div>
      </section>`;

    const fileInput = $("#stFile", view);
    $("#stUploadBtn", view)?.addEventListener("click", () => fileInput.click());
    $$("[data-zoom]", view).forEach((b) => b.addEventListener("click", () => {
      $$("[data-zoom]", view).forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      zoom = Number(b.dataset.zoom);
      renderCanvas();
    }));

    async function uploadFile(file) {
      const progress = $("#stProgress", view);
      progress.hidden = false;
      try {
        const form = new FormData();
        form.append("file", file);
        const res = await fetch("/api/document/upload", { method: "POST", body: form });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || `Upload failed (${res.status})`);
        doc = data;
        HF.state.studioDoc = doc;
        selectedId = doc.pages?.[0]?.boxes?.[0]?.id || null;
        renderAll();
        await refreshPicker();
        HF.toast(`Extracted ${doc.pages.reduce((a, p) => a + p.boxes.length, 0)} text box(es) from ${doc.pages.length} page(s).`, "ok");
      } catch (e) { HF.toast(e.message, "error"); }
      finally { progress.hidden = true; }
    }
    fileInput?.addEventListener("change", () => { if (fileInput.files?.[0]) uploadFile(fileInput.files[0]); fileInput.value = ""; });
    $("#stDemo", view)?.addEventListener("click", () => uploadFile(new File([DEMO_TEXT], "demo-report.txt", { type: "text/plain" })));

    async function refreshPicker() {
      try {
        const data = await HF.api("/api/documents");
        const picker = $("#stDocPicker", view);
        picker.innerHTML = `<option value="">Open saved document…</option>` + (data.documents || []).map((d) => `<option value="${d.id}" ${doc && d.id === doc.id ? "selected" : ""}>${HF.esc(d.title)} (${d.pages}p · ${d.boxes} boxes)</option>`).join("");
      } catch {}
    }
    $("#stDocPicker", view)?.addEventListener("change", async (e) => {
      if (!e.target.value) return;
      doc = await HF.api(`/api/document/${e.target.value}`);
      HF.state.studioDoc = doc;
      selectedId = doc.pages?.[0]?.boxes?.[0]?.id || null;
      renderAll();
    });

    function allBoxes() { return (doc?.pages || []).flatMap((p) => p.boxes); }
    function findBox(id) { return allBoxes().find((b) => b.id === id); }

    function renderStyles() {
      const root = $("#stStyles", view);
      if (!doc) { root.innerHTML = `<p class="muted small">Upload a document to extract its formatting.</p>`; return; }
      root.innerHTML = doc.styles.map((s) => `
        <div class="style-row">
          <span style="width:22px;height:22px;border-radius:6px;background:${HF.esc(s.key.split("|")[2] || "#888")};border:1px solid var(--line2);flex:0 0 auto"></span>
          <span style="flex:1;min-width:0"><strong class="tiny" style="display:block;word-break:break-word">${HF.esc(s.label)}</strong><span class="muted tiny">${s.count} box(es)</span></span>
          <label class="tiny muted" data-tip-title="Lock this style" data-tip="Boxes using this formatting are set aside and excluded from Humanize all. Their words and formatting stay exactly as uploaded.">lock <input type="checkbox" data-lock="${HF.esc(s.key)}" ${s.locked ? "checked" : ""}></label>
        </div>`).join("");
      $$("[data-lock]", root).forEach((c) => c.addEventListener("change", async () => {
        doc = await HF.api(`/api/document/${doc.id}/styles/lock`, { method: "POST", body: { key: c.dataset.lock, locked: c.checked } });
        HF.state.studioDoc = doc;
        renderCanvas(); renderBoxes();
        HF.toast(c.checked ? "Style locked — its boxes are now set aside." : "Style unlocked.", "ok");
      }));
    }
    function renderBoxes() {
      const root = $("#stBoxes", view);
      if (!doc) { root.innerHTML = `<p class="muted small">No boxes yet.</p>`; return; }
      const lockedKeys = new Set(doc.styles.filter((s) => s.locked).map((s) => s.key));
      root.innerHTML = allBoxes().map((b) => `
        <button type="button" class="box-row ${b.id === selectedId ? "active" : ""}" data-box="${b.id}">
          <strong>p${b.page + 1} · ${HF.esc(b.font)} ${b.size}pt${b.bold ? " B" : ""}${b.italic ? " I" : ""}</strong>${b.humanized ? ' <span class="pill pill-ok">humanized</span>' : ""}${lockedKeys.has(b.style_key) ? ' <span class="pill pill-warn">style locked</span>' : ""}
          <span style="display:block;margin-top:3px">${HF.esc(b.text.slice(0, 90))}…</span>
        </button>`).join("") || `<p class="muted small">No text found. This PDF may be scanned images — OCR is not built in.</p>`;
      $$("[data-box]", root).forEach((el) => el.addEventListener("click", () => { selectedId = el.dataset.box; renderBoxes(); renderCanvas(); renderInspector(); }));
    }
    function renderCanvas() {
      const root = $("#stCanvas", view);
      if (!doc) {
        root.innerHTML = `<div class="card" style="text-align:center;padding:44px 20px;background:var(--panel)"><div style="font-size:40px;color:var(--blue)">▣</div><h3 style="color:var(--text)">Your canvas is empty</h3><p class="muted">Upload a PDF or try the demo document. Text boxes will appear here at their true positions, ready to humanize in place.</p></div>`;
        return;
      }
      const lockedKeys = new Set(doc.styles.filter((s) => s.locked).map((s) => s.key));
      root.innerHTML = doc.pages.map((page) => `
        <div class="sheet" style="width:${zoom}%;max-width:760px;aspect-ratio:${page.width}/${page.height};margin-bottom:22px" data-page="${page.index}">
          ${page.boxes.map((b) => {
            const left = (b.x / page.width) * 100, top = (b.y / page.height) * 100;
            const w = Math.max(6, (b.w / page.width) * 100), h = Math.max(3, (b.h / page.height) * 100);
            const fs = Math.max(6, (b.size / page.width) * 100);
            return `<div class="sheet-box ${b.id === selectedId ? "selected" : ""} ${lockedKeys.has(b.style_key) ? "locked-style" : ""}" data-box="${b.id}" title="${HF.esc(b.font)} ${b.size}pt" style="left:${left}%;top:${top}%;width:${w}%;min-height:${h}%;font-family:${b.font.includes("Times") ? "Georgia,serif" : "Arial,sans-serif"};font-size:${fs}cqw;line-height:1.25;color:${HF.esc(b.color)};font-weight:${b.bold ? 700 : 400};font-style:${b.italic ? "italic" : "normal"}">${HF.esc(b.text)}${b.humanized ? '<span class="hb">HF</span>' : ""}</div>`;
          }).join("")}
        </div>`).join("");
      $$(".sheet-box", root).forEach((el) => el.addEventListener("click", () => { selectedId = el.dataset.box; renderBoxes(); renderCanvas(); renderInspector(); }));
      $("#stMeta", view).textContent = `${doc.title} · ${doc.pages.length} page(s) · ${allBoxes().length} text boxes · ${doc.styles.length} formatting styles · ${doc.styles.filter((s) => s.locked).length} locked`;
    }
    function renderInspector() {
      const root = $("#stInspector", view);
      const box = findBox(selectedId);
      if (!box) {
        root.innerHTML = `<p class="muted small">Select a text box to edit its words and formatting. Humanizing changes words only; position, size, font, color and weight stay put.</p>`;
        return;
      }
      root.innerHTML = `
        <div class="space-between"><h3 style="margin:0">Text box</h3><span class="pill ${box.humanized ? "pill-ok" : "pill-blue"}">${box.humanized ? "humanized ✓" : "original"}</span></div>
        <p class="muted tiny" style="margin:6px 0 12px">Page ${box.page + 1} · ${HF.esc(box.font)} · x${box.x} y${box.y} · style set aside as “${HF.esc((doc.styles.find((s) => s.key === box.style_key) || {}).label || box.style_key)}”</p>
        <div class="field"><label for="inspText">Words</label><textarea id="inspText" rows="6">${HF.esc(box.text)}</textarea></div>
        <div class="grid grid-2" style="gap:0 12px">
          <div class="field"><label for="inspSize">Size (pt)</label><input id="inspSize" type="number" min="6" max="96" step="0.5" value="${box.size}"></div>
          <div class="field"><label for="inspColor">Color</label><input id="inspColor" type="color" value="${HF.esc(box.color)}" style="height:42px;padding:4px"></div>
        </div>
        <div class="row" style="margin-bottom:12px">
          <label class="row small"><input type="checkbox" id="inspBold" ${box.bold ? "checked" : ""}> Bold</label>
          <label class="row small"><input type="checkbox" id="inspItalic" ${box.italic ? "checked" : ""}> Italic</label>
        </div>
        <div class="field"><label for="inspFont">Font family (detected)</label><input id="inspFont" type="text" value="${HF.esc(box.font)}"></div>
        <div class="row" style="justify-content:space-between">
          <button class="btn btn-ghost btn-sm" id="inspApply" type="button">Apply edits</button>
          <button class="btn btn-violet btn-sm" id="inspHumanize" type="button">Humanize this box ⚔</button>
        </div>
        <p class="muted tiny" style="margin-top:12px">Formatting is stored separately from words. Export reapplies it exactly.</p>`;
      $("#inspApply", root)?.addEventListener("click", async () => {
        doc = await HF.api(`/api/document/${doc.id}/boxes/${box.id}`, {
          method: "PATCH",
          body: { text: $("#inspText", root).value, size: Number($("#inspSize", root).value), color: $("#inspColor", root).value, bold: $("#inspBold", root).checked, italic: $("#inspItalic", root).checked, font: $("#inspFont", root).value },
        });
        HF.state.studioDoc = doc;
        renderAll();
        HF.toast("Box updated — formatting saved separately from words.", "ok");
      });
      $("#inspHumanize", root)?.addEventListener("click", async (ev) => {
        HF.setLoading(ev.currentTarget, true, "Humanizing box…");
        try {
          doc = await HF.api(`/api/document/${doc.id}/humanize`, { method: "POST", body: { box_ids: [box.id], model: $("#stModel", view).value, options: { tone: vals["generation.tone"] || "natural", strength: Number(vals["generation.strength"] ?? 60), seed: Number(vals["generation.seed"] ?? 7) } } });
          HF.state.studioDoc = doc;
          renderAll();
          HF.toast("Box humanized. Formatting restored around the new words.", "ok");
        } catch (e) { HF.toast(e.message, "error"); }
        finally { HF.setLoading(ev.currentTarget, false); }
      });
    }
    function renderAll() { renderStyles(); renderBoxes(); renderCanvas(); renderInspector(); }

    $("#stHumanizeAll", view)?.addEventListener("click", async (ev) => {
      if (!doc) { HF.toast("Upload a document first."); return; }
      HF.setLoading(ev.currentTarget, true, "Humanizing every box…");
      try {
        doc = await HF.api(`/api/document/${doc.id}/humanize`, { method: "POST", body: { model: $("#stModel", view).value, options: { tone: vals["generation.tone"] || "natural", strength: Number(vals["generation.strength"] ?? 60), seed: Number(vals["generation.seed"] ?? 7) } } });
        HF.state.studioDoc = doc;
        renderAll();
        HF.toast(`${doc.last_humanized_boxes || 0} box(es) humanized. Locked styles untouched.`, "ok");
      } catch (e) { HF.toast(e.message, "error"); }
      finally { HF.setLoading(ev.currentTarget, false); }
    });
    $("#stAddBox", view)?.addEventListener("click", async () => {
      if (!doc) { HF.toast("Upload a document first."); return; }
      doc = await HF.api(`/api/document/${doc.id}/boxes`, { method: "POST", body: { page: 0, text: "New headline — edit me", size: 20, bold: true, color: "#c2622a" } });
      HF.state.studioDoc = doc;
      selectedId = doc.pages[0].boxes[doc.pages[0].boxes.length - 1].id;
      renderAll();
    });
    async function exportAs(format) {
      if (!doc) { HF.toast("Upload a document first."); return; }
      const res = await fetch(`/api/document/${doc.id}/export`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ format }) });
      if (!res.ok) { const problem = await res.json().catch(() => ({})); HF.toast(problem.detail || "Export failed.", "error"); return; }
      const blob = await res.blob();
      HF.download(`${doc.title}.${format === "txt" ? "txt" : "pdf"}`, blob);
      HF.toast(`Exported ${format.toUpperCase()}. Review the result before sharing.`, "ok");
    }
    $("#stExportPdf", view)?.addEventListener("click", () => exportAs("pdf"));
    $("#stExportTxt", view)?.addEventListener("click", () => exportAs("txt"));
    window.addEventListener("hf:import", (e) => {
      if (!document.getElementById("stFile")) return;
      uploadFile(new File([e.detail.text], e.detail.name || "imported.txt", { type: "text/plain" }));
    });

    await refreshPicker();
    renderAll();
  };
})();
