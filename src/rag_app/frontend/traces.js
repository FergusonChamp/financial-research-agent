(() => {
  const listEl = document.getElementById("traceList");
  const timelineEl = document.getElementById("spanTimeline");
  const detailEl = document.getElementById("spanDetail");
  const metaEl = document.getElementById("traceMeta");
  const curatedEl = document.getElementById("curatedView");

  function fmt(v) {
    try {
      return JSON.stringify(v, null, 2);
    } catch (_) {
      return String(v);
    }
  }

  function esc(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function section(title, bodyHtml) {
    return `<section class="curated-block"><h3>${esc(title)}</h3>${bodyHtml}</section>`;
  }

  function kv(obj) {
    if (!obj || typeof obj !== "object") return `<p class="muted">—</p>`;
    const rows = Object.entries(obj)
      .map(
        ([k, v]) =>
          `<div class="kv-row"><span class="muted">${esc(k)}</span><span>${esc(
            typeof v === "object" ? JSON.stringify(v) : v
          )}</span></div>`
      )
      .join("");
    return `<div class="kv-list">${rows || '<p class="muted">—</p>'}</div>`;
  }

  function chunkList(chunks) {
    if (!chunks || !chunks.length) return `<p class="muted">No chunks</p>`;
    return `<ul class="mini-list">${chunks
      .slice(0, 12)
      .map((c) => {
        const id = c.chunk_id || c.id || "?";
        const score = c.score != null ? Number(c.score).toFixed(3) : "—";
        const src = c.source_path || c.source || "";
        const strat = c.chunk_strategy ? ` · ${c.chunk_strategy}` : "";
        return `<li><strong>${esc(id)}</strong> · ${esc(score)}${
          src ? ` · ${esc(src)}` : ""
        }${esc(strat)}</li>`;
      })
      .join("")}</ul>`;
  }

  function renderCurated(curated) {
    if (!curated || !curated.overview) {
      curatedEl.innerHTML = "<p class='muted'>No curated summary</p>";
      return;
    }
    const o = curated.overview || {};
    const p = curated.pipeline || {};
    const memory = p.memory || {};
    const query = p.query || {};
    const retrieval = p.retrieval || {};
    const rerank = p.rerank || {};
    const context = p.context || {};
    const generation = p.generation || {};
    const verification = p.verification || {};
    const grouped = context.grouped_by_type || {};
    const groupKeys = Object.keys(grouped);

    curatedEl.innerHTML = [
      section(
        "Overview",
        kv({
          query: o.query,
          session_id: o.session_id,
          status: o.status,
          latency_ms: o.latency_ms,
          final_answer: o.final_answer,
        })
      ),
      section(
        "Router",
        kv({
          need_rag: (p.router || {}).need_rag,
          reason: (p.router || {}).reason,
          route: (p.router || {}).route,
        })
      ),
      section(
        "Memory",
        `${kv({
          stm_hits: memory.stm_hits,
          ltm_hits: memory.ltm_hits,
          memory_item_count: memory.memory_item_count,
        })}${
          (memory.items || []).length
            ? `<ul class="mini-list">${memory.items
                .slice(0, 8)
                .map(
                  (it) =>
                    `<li>${esc(it.memory_kind || it.type || "memory")}: ${esc(
                      it.preview || ""
                    )}</li>`
                )
                .join("")}</ul>`
            : ""
        }`
      ),
      section(
        "Query",
        kv({
          original: query.original,
          rewritten_queries: query.rewritten_queries,
          sub_queries: query.sub_queries,
        })
      ),
      section(
        "Retrieval",
        `${kv({
          strategy: retrieval.strategy,
          hyde_queries_count: retrieval.hyde_queries_count,
          queries: retrieval.queries,
        })}${chunkList(retrieval.chunks)}`
      ),
      section(
        "Rerank",
        `${kv({ reranker: rerank.reranker })}${
          (rerank.before || []).length || (rerank.after || []).length
            ? `<div class="muted">before</div>${chunkList(
                rerank.before
              )}<div class="muted">after</div>${chunkList(rerank.after)}`
            : "<p class='muted'>No rerank scores</p>"
        }`
      ),
      section(
        "Context",
        `${kv({ count: context.count })}${
          groupKeys.length
            ? `<ul class="mini-list">${groupKeys
                .map(
                  (k) =>
                    `<li><strong>${esc(k)}</strong>: ${
                      (grouped[k] || []).length
                    }</li>`
                )
                .join("")}</ul>`
            : "<p class='muted'>No grouped items</p>"
        }`
      ),
      section(
        "Generation",
        kv({
          model: generation.model,
          route: generation.route,
          answer: generation.answer,
        })
      ),
      section(
        "Verification",
        kv({
          verified: verification.verified,
          confidence: verification.confidence,
          reason: verification.reason,
        })
      ),
    ].join("");
  }

  function renderTimeline(trace) {
    timelineEl.innerHTML = "";
    const spans = trace.spans || [];
    if (!spans.length) {
      timelineEl.innerHTML = "<li class='muted'>No spans</li>";
      return;
    }
    spans.forEach((span, i) => {
      const li = document.createElement("li");
      li.className = "timeline-item";
      const ms =
        span.duration_ms != null ? `${Number(span.duration_ms).toFixed(1)} ms` : "—";
      li.innerHTML = `<button type="button" class="linkish span-btn" data-idx="${i}">
        <strong>${esc(span.name || "?")}</strong>
        <span class="muted">${esc(ms)} · ${esc(span.status || "")}</span>
      </button>`;
      timelineEl.appendChild(li);
    });
    timelineEl.querySelectorAll(".span-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const span = spans[Number(btn.dataset.idx)];
        detailEl.textContent = fmt({
          name: span.name,
          status: span.status,
          duration_ms: span.duration_ms,
          input: span.input,
          output: span.output,
          metadata: span.metadata,
          error: span.error,
        });
      });
    });
    const first = timelineEl.querySelector(".span-btn");
    if (first) first.click();
  }

  async function openTrace(id) {
    const res = await fetch(`/api/traces/${encodeURIComponent(id)}`);
    if (!res.ok) {
      curatedEl.innerHTML = "<p class='muted'>Failed to load trace</p>";
      detailEl.textContent = "Failed to load trace";
      return;
    }
    const payload = await res.json();
    const trace = payload.raw || payload;
    const curated = payload.curated || null;
    renderCurated(curated);
    metaEl.textContent = fmt(curated || { overview: { trace_id: trace.trace_id } });
    renderTimeline(trace);
  }

  async function loadList() {
    const res = await fetch("/api/traces?limit=40");
    const data = await res.json();
    listEl.innerHTML = "";
    const traces = data.traces || [];
    if (!traces.length) {
      listEl.innerHTML =
        "<li class='muted'>No traces yet. Ask a question on Assistant.</li>";
      return;
    }
    traces.forEach((t) => {
      const li = document.createElement("li");
      li.innerHTML = `<button type="button" class="linkish trace-btn">
        <div><strong>${esc((t.query || "").slice(0, 80))}</strong></div>
        <div class="muted">${esc(t.trace_id)} · ${esc(t.status || "")} · ${
        t.span_count || 0
      } spans</div>
      </button>`;
      li.querySelector("button").addEventListener("click", () => openTrace(t.trace_id));
      listEl.appendChild(li);
    });
    const params = new URLSearchParams(location.search);
    const focus = params.get("id");
    if (focus) openTrace(focus);
  }

  window.RAGApp.renderNav("traces");
  window.RAGApp.renderFooter();
  loadList();
})();
