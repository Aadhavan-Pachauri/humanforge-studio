(function () {
  const { $, $$, HF } = window;
  const view = $("#view");
  async function render() {
    const hash = location.hash.replace(/^#\/?/, "") || "paraphrase";
    const route = hash.split("/")[0];
    const [title, subtitle] = HF.routes[route] || HF.routes.dashboard;
    $("#pageTitle").textContent = title;
    $("#pageSubtitle").textContent = subtitle;
    document.title = `${title} · HumanForge Studio`;
    $$("#mainNav a").forEach((a) => a.classList.toggle("active", a.dataset.route === route));
    $("#sidebar")?.classList.remove("open");
    const page = HF.pages[route] || HF.pages.dashboard;
    view.innerHTML = `<p class="muted" style="padding:30px">Loading ${HF.esc(title)}…</p>`;
    try {
      await page(view);
      view.focus({ preventScroll: true });
      window.scrollTo({ top: 0 });
    } catch (e) {
      view.innerHTML = `<div class="card" style="border-color:rgba(255,107,122,.4)"><h3>Something went wrong</h3><p class="muted">${HF.esc(e.message || String(e))}</p><p class="muted small">If you see a model error, open <a href="#/models" style="color:var(--blue)">Models &amp; GPUs</a> — the demo engine keeps every tool usable without downloads.</p><button class="btn btn-primary" onclick="location.reload()">Reload</button></div>`;
    }
  }
  window.addEventListener("hashchange", render);
  document.addEventListener("DOMContentLoaded", render);
  // Search results should hide after navigation
  document.addEventListener("click", (e) => {
    if (e.target.closest("#searchResults a")) {
      $("#searchResults").hidden = true;
      $("#globalSearch").value = "";
    }
  });
})();
