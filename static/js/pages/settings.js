(function () {
  const { $, $$, HF } = window;
  HF.pages.settings = async (view) => {
    let schema = HF.settings;
    try { schema = await HF.api("/api/settings"); HF.settings = schema; } catch {}
    const groups = schema.groups || [];
    const fields = schema.fields || [];
    const values = schema.values || {};
    const icons = { wand: "✦", scan: "◎", swords: "⚔", sliders: "☰", cpu: "⬢" };

    function control(f) {
      const v = values[f.key] ?? f.default;
      const tipAttrs = `data-tip-title="${HF.esc(f.label)}" data-tip="${HF.esc(f.description)}"`;
      if (f.type === "toggle") {
        return `<label class="toggle" ${tipAttrs} data-tip-meta="Boolean · default: ${f.default ? "on" : "off"}"><input type="checkbox" data-setting="${f.key}" ${v ? "checked" : ""}><span class="toggle-track"></span></label>`;
      }
      if (f.type === "select") {
        return `<select data-setting="${f.key}" ${tipAttrs}>${(f.options || []).map((o) => `<option value="${HF.esc(o.value)}" ${String(o.value) === String(v) ? "selected" : ""}>${HF.esc(o.label)}</option>`).join("")}</select>`;
      }
      if (f.type === "range") {
        const suffix = f.unit ? ` ${f.unit}` : "";
        return `<div class="range-row"><input type="range" data-setting="${f.key}" min="${f.min}" max="${f.max}" step="${f.step}" value="${v}" ${tipAttrs}><span class="range-val" data-range-val="${f.key}">${v}${suffix}</span></div>`;
      }
      if (f.type === "number") {
        return `<input type="number" data-setting="${f.key}" min="${f.min}" max="${f.max}" value="${v}" ${tipAttrs}>`;
      }
      return `<input type="text" data-setting="${f.key}" value="${HF.esc(v)}" ${tipAttrs}>`;
    }
    function row(f) {
      return `<div class="setting-row">
        <div><h4><span tabindex="0" data-tip-title="${HF.esc(f.label)}" data-tip="${HF.esc(f.description)}" data-tip-meta="${HF.esc(f.key)} · default: ${HF.esc(String(f.default))}${f.restart_required ? " · restart required" : ""}" style="cursor:help;border-bottom:1px dotted var(--blue)">${HF.esc(f.label)}</span>
          ${f.restart_required ? '<span class="pill pill-warn" data-tip-title="Restart required" data-tip="This setting is read when the server starts. Save it, then restart with ./run.sh (or your process manager) to apply.">restart required</span>' : ""}
          ${f.advanced ? '<span class="pill">advanced</span>' : ""}</h4>
        <p>${HF.esc(f.description)}</p><p class="tiny faint" style="margin-top:4px">${HF.esc(f.key)}</p></div>
        <div class="setting-control">${control(f)}</div></div>`;
    }
    function groupSection(g) {
      const gf = fields.filter((f) => f.group === g.id);
      const normal = gf.filter((f) => !f.advanced);
      const advanced = gf.filter((f) => f.advanced);
      return `<section class="card" id="set-${g.id}" style="scroll-margin-top:96px">
        <div class="card-head"><div><h2>${icons[g.icon] || "•"} ${HF.esc(g.label)}</h2><p class="muted" style="margin:0">${HF.esc(g.description)}</p></div>
        <button class="btn btn-sm btn-ghost" data-reset-group="${g.id}" type="button">Reset group</button></div>
        ${normal.map(row).join("")}
        ${advanced.length ? `<details class="advanced"><summary>Advanced ${HF.esc(g.label.toLowerCase())} settings (${advanced.length})</summary>${advanced.map(row).join("")}</details>` : ""}
      </section>`;
    }
    view.innerHTML = `
      <div class="settings-layout">
        <aside class="card settings-nav" aria-label="Settings sections">
          <strong style="padding:4px 10px">Sections</strong>
          ${groups.map((g) => `<a href="#set-${g.id}" data-setnav="${g.id}">${icons[g.icon] || "•"} ${HF.esc(g.label)}</a>`).join("")}
          <hr style="border-color:var(--line);width:100%">
          <button class="btn btn-primary" id="setSave" type="button">Save changes</button>
          <button class="btn btn-ghost" id="setResetAll" type="button">Reset everything</button>
          <p class="muted tiny" style="padding:0 8px">Hover any label or control for <strong>3 seconds</strong> (configurable below) to read its explanation. Keyboard focus shows it faster.</p>
          <p class="muted tiny" style="padding:0 8px">Settings persist to <span class="kbd">data/settings.json</span> and apply immediately, except those marked <span class="pill pill-warn">restart required</span>.</p>
        </aside>
        <div style="display:flex;flex-direction:column;gap:var(--gap)">${groups.map(groupSection).join("")}
          <div class="card"><h3>About these settings</h3><p class="muted">Every label, control and badge on this page carries the same delayed tooltip you are using right now. Try hovering the <strong>Tooltip delay</strong> control under Interface — change it to 6 seconds and feel the difference, or drop it to 500 ms for instant help. Your choice applies everywhere, instantly.</p></div>
        </div>
      </div>`;

    // Scrollspy-lite
    const navLinks = $$("[data-setnav]", view);
    const sections = groups.map((g) => document.getElementById(`set-${g.id}`)).filter(Boolean);
    const spy = new IntersectionObserver((entries) => {
      entries.forEach((en) => {
        if (en.isIntersecting) {
          navLinks.forEach((a) => a.classList.toggle("active", a.dataset.setnav === en.target.id.replace("set-", "")));
        }
      });
    }, { rootMargin: "-30% 0px -60% 0px" });
    sections.forEach((s) => spy.observe(s));
    navLinks.forEach((a) => a.addEventListener("click", (e) => {
      e.preventDefault();
      document.getElementById(a.getAttribute("href").slice(1))?.scrollIntoView({ behavior: "smooth", block: "start" });
    }));

    $$("[data-setting]", view).forEach((el) => {
      el.addEventListener("input", () => {
        if (el.type === "range") {
          const f = fields.find((x) => x.key === el.dataset.setting);
          const valEl = $(`[data-range-val="${CSS.escape(el.dataset.setting)}"]`, view);
          if (valEl) valEl.textContent = `${el.value}${f.unit ? " " + f.unit : ""}`;
          if (el.dataset.setting === "interface.tooltip_delay") {
            HF.settings.values["interface.tooltip_delay"] = Number(el.value);
          }
        }
      });
    });

    async function saveSettings(payloadValues, label = "Settings saved.") {
      const res = await HF.api("/api/settings", { method: "PUT", body: { values: payloadValues } });
      HF.settings.values = res.values;
      HF.applyPrefs(res.values);
      await HF.refreshSystem?.();
      HF.toast(label, "ok");
      return res;
    }
    $("#setSave", view)?.addEventListener("click", async (ev) => {
      HF.setLoading(ev.currentTarget, true, "Saving…");
      try {
        const payload = {};
        $$("[data-setting]", view).forEach((el) => {
          const f = fields.find((x) => x.key === el.dataset.setting);
          if (!f) return;
          if (f.type === "toggle") payload[f.key] = el.checked;
          else if (f.type === "range") payload[f.key] = f.step >= 1 ? Number(el.value) : Number(el.value);
          else if (f.type === "number") payload[f.key] = Number(el.value);
          else payload[f.key] = el.value;
        });
        await saveSettings(payload);
      } catch (e) { HF.toast(e.message, "error"); }
      finally { HF.setLoading(ev.currentTarget, false); }
      HF.pages.settings(view);
    });
    // Auto-save toggles/selects immediately for snappiness; sliders save on Save (except tooltip delay previews).
    $$("[data-setting]", view).forEach((el) => {
      const f = fields.find((x) => x.key === el.dataset.setting);
      if (!f || f.type === "range") return;
      el.addEventListener("change", async () => {
        try {
          const value = f.type === "toggle" ? el.checked : f.type === "number" ? Number(el.value) : el.value;
          await saveSettings({ [f.key]: value }, `${f.label} updated.`);
        } catch (e) { HF.toast(e.message, "error"); }
      });
    });
    $$("[data-reset-group]", view).forEach((b) => b.addEventListener("click", async () => {
      const keys = fields.filter((f) => f.group === b.dataset.resetGroup).map((f) => f.key);
      await HF.api("/api/settings/reset", { method: "POST", body: { keys } });
      HF.toast("Group reset to defaults.", "ok");
      HF.pages.settings(view);
    }));
    $("#setResetAll", view)?.addEventListener("click", async () => {
      if (!confirm("Reset ALL settings to defaults?")) return;
      await HF.api("/api/settings/reset", { method: "POST", body: {} });
      HF.toast("All settings reset.", "ok");
      HF.pages.settings(view);
    });
  };
})();
