(() => {
  const { renderNav, renderFooter } = window.RAGApp;
  renderNav("evaluation");
  renderFooter();

  const tbody = document.querySelector("#metricsTable tbody");
  const hint = document.getElementById("evalHint");
  const ranking = document.getElementById("rankingPreview");
  const refreshBtn = document.getElementById("refreshBtn");

  function fmt(v, digits = 3) {
    if (v == null || Number.isNaN(Number(v))) return "—";
    return Number(v).toFixed(digits);
  }

  function load() {
    tbody.innerHTML = "";
    hint.hidden = true;
    ranking.textContent = "Loading…";
    return fetch("/api/evaluation")
      .then((r) => r.json())
      .then((data) => {
        if (!data.available || data.hint) {
          hint.hidden = false;
          hint.className =
            data.kind === "matrix" && data.available ? "banner" : "banner warn";
          hint.textContent =
            data.hint ||
            (data.available
              ? `Showing ${data.kind || "results"} from ${data.source_path || "disk"}`
              : "No benchmark results found.");
        }
        if (data.kind === "matrix" && data.available && !data.hint) {
          hint.hidden = false;
          hint.className = "banner";
          const ds = data.dataset ? ` · dataset ${data.dataset}` : "";
          const ts = data.generated_at ? ` · ${data.generated_at}` : "";
          hint.textContent = `Matrix comparison${ds}${ts}`;
        }
        (data.experiments || []).forEach((row) => {
          const tr = document.createElement("tr");
          const latency =
            row.latency_ms == null ? "—" : `${Math.round(row.latency_ms)} ms`;
          const rerank =
            row.rerank === true ? "on" : row.rerank === false ? "off" : "—";
          tr.innerHTML = `
            <td>${row.chunk_strategy || "—"}</td>
            <td>${row.retrieval_strategy || "—"}</td>
            <td>${rerank}</td>
            <td>${fmt(row.recall)}</td>
            <td>${fmt(row.mrr)}</td>
            <td>${latency}</td>
            <td>${fmt(row.citation_accuracy)}</td>
          `;
          tbody.appendChild(tr);
        });
        ranking.textContent = data.ranking_preview || "(no ranking.md)";
      })
      .catch((err) => {
        hint.hidden = false;
        hint.className = "banner warn";
        hint.textContent = String(err.message || err);
        ranking.textContent = "";
      });
  }

  refreshBtn.addEventListener("click", () => load());
  load();
})();
