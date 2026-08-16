(() => {
  const form = document.getElementById("uploadForm");
  const fileInput = document.getElementById("fileInput");
  const resultEl = document.getElementById("uploadResult");
  const statusEl = document.getElementById("indexStatus");
  const listEl = document.getElementById("strategyList");
  const btn = document.getElementById("uploadBtn");

  async function refreshStatus() {
    const s = await window.RAGApp.fetchStatus();
    statusEl.textContent = s.ready
      ? `Ready · active ${s.active_collection || s.collection}`
      : s.message || "Not ready";
    listEl.innerHTML = "";
    (s.available_chunk_strategies || []).forEach((row) => {
      const li = document.createElement("li");
      li.innerHTML = `<strong>${row.id}</strong>
        <div class="muted">${row.collection} · ${row.ready ? "ready" : "missing"} · chunks=${row.chunks ?? "—"}</div>`;
      listEl.appendChild(li);
    });
  }

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const file = fileInput.files && fileInput.files[0];
    if (!file) {
      resultEl.textContent = "Choose a .md / .txt file first";
      return;
    }
    btn.disabled = true;
    resultEl.textContent = "Indexing…";
    try {
      const body = new FormData();
      body.append("file", file);
      const res = await fetch("/api/knowledge/upload", { method: "POST", body });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || res.statusText);
      resultEl.textContent = JSON.stringify(data, null, 2);
      await refreshStatus();
    } catch (err) {
      resultEl.textContent = String(err.message || err);
    } finally {
      btn.disabled = false;
    }
  });

  window.RAGApp.renderNav("knowledge");
  window.RAGApp.renderFooter();
  refreshStatus().catch((e) => {
    statusEl.textContent = String(e.message || e);
  });
})();
