(() => {
  const { renderNav, renderFooter, fetchStatus, updateSession, connectChat } = window.RAGApp;
  renderNav("home");
  renderFooter();

  const chatLog = document.getElementById("chatLog");
  const timeline = document.getElementById("timeline");
  const chunksEl = document.getElementById("chunks");
  const banner = document.getElementById("readyBanner");
  const form = document.getElementById("chatForm");
  const input = document.getElementById("chatInput");
  const sendBtn = document.getElementById("sendBtn");
  const runStatus = document.getElementById("runStatus");
  const chunkEl = document.getElementById("chunkStrategy");
  const retrievalEl = document.getElementById("retrievalStrategy");
  const topKEl = document.getElementById("topK");
  const tempEl = document.getElementById("devTemp");
  const ctxEl = document.getElementById("devCtx");
  const expandEl = document.getElementById("devExpand");
  const traceEl = document.getElementById("devTrace");

  let conversationId = null;
  let ws = null;
  let assistantBody = null;
  let ready = false;
  let busy = false;
  let traceMode = localStorage.getItem("rag_trace") || "nodes";

  const PRIMARY = new Set([
    "Query Analysis",
    "Retrieval",
    "Context Assembly",
    "Generation",
  ]);

  if (traceEl) {
    traceEl.value = traceMode;
    traceEl.addEventListener("change", () => {
      traceMode = traceEl.value;
      localStorage.setItem("rag_trace", traceMode);
    });
  }

  function appendBubble(role, text) {
    const div = document.createElement("div");
    div.className = `bubble ${role}`;
    div.innerHTML = `<span class="who">${role === "user" ? "You" : "Assistant"}</span>`;
    const body = document.createElement("div");
    body.textContent = text;
    div.appendChild(body);
    chatLog.appendChild(div);
    chatLog.scrollTop = chatLog.scrollHeight;
    return body;
  }

  function setBusy(on) {
    busy = on;
    input.disabled = !ready || busy;
    sendBtn.disabled = !ready || busy;
    if (runStatus) {
      runStatus.hidden = !on;
      runStatus.textContent = on ? "Running…" : "";
    }
  }

  function setReadyUI(isReady) {
    ready = !!isReady;
    input.disabled = !ready || busy;
    sendBtn.disabled = !ready || busy;
    input.placeholder = ready
      ? "Ask your knowledge base…"
      : "Knowledge base not ready — prepare indexes first";
  }

  function resetTrace() {
    timeline.innerHTML = "";
    chunksEl.innerHTML = "";
    assistantBody = null;
  }

  function ensureStep(label, nodeKey) {
    if (traceMode === "nodes" && !PRIMARY.has(label)) return null;
    const key = traceMode === "full" ? nodeKey || label : label;
    let li = null;
    for (const el of timeline.querySelectorAll("li")) {
      if (el.dataset.key === key) {
        li = el;
        break;
      }
    }
    if (!li) {
      li = document.createElement("li");
      li.dataset.key = key;
      li.dataset.label = label;
      const title = traceMode === "full" && nodeKey ? `${label} · ${nodeKey}` : label;
      li.innerHTML = `<span></span><span class="ms"></span>`;
      li.querySelector("span").textContent = title;
      timeline.appendChild(li);
    }
    return li;
  }

  function paintBanner(s) {
    setReadyUI(!!s.ready);
    banner.hidden = false;
    if (s.ready) {
      banner.className = "banner";
      let text = `Ready · ${s.active_collection || s.collection} · ${s.chunk_strategy} · ${s.retrieval_strategy || "dense"}`;
      if (s.chunks != null) text += ` · ${s.chunks} vectors`;
      if (s.documents != null) text += ` · ${s.documents} docs`;
      banner.textContent = text;
    } else {
      banner.className = "banner warn";
      banner.textContent =
        s.message ||
        "Knowledge base not ready. Run: python scripts/prepare_indexes.py";
    }
  }

  function syncControls(s) {
    const avail = {};
    (s.available_chunk_strategies || []).forEach((row) => {
      avail[row.id] = row;
    });
    Array.from(chunkEl.options).forEach((opt) => {
      const row = avail[opt.value];
      opt.disabled = row ? !row.ready : true;
      if (row && row.ready && row.fallback) {
        opt.textContent = `${opt.value} (fallback)`;
      } else {
        opt.textContent = opt.value;
      }
    });
    if (s.chunk_strategy) chunkEl.value = s.chunk_strategy;
    if (chunkEl.selectedOptions[0] && chunkEl.selectedOptions[0].disabled) {
      const firstReady = Array.from(chunkEl.options).find((o) => !o.disabled);
      if (firstReady && firstReady.value !== s.chunk_strategy) {
        chunkEl.value = firstReady.value;
        pushSession({ chunk_strategy: firstReady.value }).catch(() => {});
      }
    }

    retrievalEl.value = s.retrieval_strategy || "dense";
    const rerankSync = document.getElementById("reranker");
    if (rerankSync) rerankSync.value = s.reranker || "passthrough";
    topKEl.value = s.top_k || 5;
    if (tempEl) tempEl.value = s.temperature ?? 0.2;
    if (ctxEl) ctxEl.value = s.max_context_length || 4000;
    if (expandEl) {
      if (s.expand_parent_context === true) expandEl.value = "true";
      else if (s.expand_parent_context === false) expandEl.value = "false";
      else expandEl.value = "auto";
    }
  }

  async function pushSession(partial) {
    try {
      const next = await updateSession(partial);
      paintBanner(next);
      syncControls(next);
      return next;
    } catch (err) {
      banner.hidden = false;
      banner.className = "banner warn";
      banner.textContent = String(err.message || err);
      throw err;
    }
  }

  function onEvent(ev) {
    if (ev.type === "conversation") {
      conversationId = ev.conversation_id;
      return;
    }
    if (ev.type === "node_start") {
      const li = ensureStep(ev.label || ev.node, ev.node);
      if (li) {
        li.className = "running";
        li.querySelector(".ms").textContent = "…";
      }
      return;
    }
    if (ev.type === "node_end") {
      const li = ensureStep(ev.label || ev.node, ev.node);
      if (li) {
        li.className = "success";
        li.querySelector(".ms").textContent =
          typeof ev.duration === "number" ? `${Math.round(ev.duration)}ms` : "";
      }
      return;
    }
    if (ev.type === "retrieval") {
      chunksEl.innerHTML = "";
      (ev.chunks || []).forEach((c) => {
        const card = document.createElement("div");
        card.className = "chunk";
        card.innerHTML = `<div class="meta"></div><div class="body"></div>`;
        card.querySelector(".meta").textContent = `${c.source || "source"} · ${Number(c.score || 0).toFixed(3)}`;
        card.querySelector(".body").textContent = c.content || "";
        chunksEl.appendChild(card);
      });
      return;
    }
    if (ev.type === "generation") {
      if (!assistantBody) assistantBody = appendBubble("assistant", ev.text || "");
      else assistantBody.textContent = ev.text || "";
      return;
    }
    if (ev.type === "done") {
      setBusy(false);
      if (ev.trace_id && runStatus) {
        runStatus.hidden = false;
        const href = `/traces?id=${encodeURIComponent(ev.trace_id)}`;
        runStatus.innerHTML = `Done · <a class="linkish" href="${href}">open trace ${ev.trace_id}</a>`;
      }
      return;
    }
    if (ev.type === "error") {
      setBusy(false);
      timeline.querySelectorAll("li.running").forEach((li) => {
        li.className = "failed";
      });
      appendBubble("assistant", `Unable to complete: ${ev.message || "error"}`);
    }
  }

  async function ensureWs() {
    if (ws && ws.readyState === WebSocket.OPEN) return ws;
    ws = await connectChat(onEvent);
    ws.addEventListener("close", () => {
      ws = null;
      if (busy) setBusy(false);
    });
    return ws;
  }

  chunkEl.addEventListener("change", () => {
    pushSession({ chunk_strategy: chunkEl.value }).catch(() => {});
  });
  retrievalEl.addEventListener("change", () => {
    pushSession({ retrieval_strategy: retrievalEl.value }).catch(() => {});
  });
  const rerankEl = document.getElementById("reranker");
  if (rerankEl) {
    rerankEl.addEventListener("change", () => {
      pushSession({ reranker: rerankEl.value }).catch(() => {});
    });
  }
  topKEl.addEventListener("change", () => {
    pushSession({ top_k: Number(topKEl.value) }).catch(() => {});
  });
  if (tempEl) {
    tempEl.addEventListener("change", () => {
      pushSession({ temperature: Number(tempEl.value) }).catch(() => {});
    });
  }
  if (ctxEl) {
    ctxEl.addEventListener("change", () => {
      pushSession({ max_context_length: Number(ctxEl.value) }).catch(() => {});
    });
  }
  if (expandEl) {
    expandEl.addEventListener("change", () => {
      const v = expandEl.value;
      const payload =
        v === "auto"
          ? { expand_parent_context: null }
          : { expand_parent_context: v === "true" };
      pushSession(payload).catch(() => {});
    });
  }

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const text = input.value.trim();
    if (!text || busy) return;
    if (!ready) {
      appendBubble(
        "assistant",
        "Knowledge base is not ready yet. Run: python scripts/prepare_indexes.py"
      );
      return;
    }
    input.value = "";
    resetTrace();
    appendBubble("user", text);
    setBusy(true);
    const payload = {
      message: text,
      conversation_id: conversationId,
      chunk_strategy: chunkEl.value,
      retrieval_strategy: retrievalEl.value || "dense",
      top_k: Number(topKEl.value),
    };
    if (rerankEl) payload.reranker = rerankEl.value;
    if (tempEl) payload.temperature = Number(tempEl.value);
    if (ctxEl) payload.max_context_length = Number(ctxEl.value);
    if (expandEl && expandEl.value !== "auto") {
      payload.expand_parent_context = expandEl.value === "true";
    }
    try {
      const socket = await ensureWs();
      socket.send(JSON.stringify(payload));
    } catch (err) {
      setBusy(false);
      appendBubble("assistant", String(err.message || err));
    }
  });

  fetchStatus()
    .then((s) => {
      paintBanner(s);
      syncControls(s);
    })
    .catch(() => {
      setReadyUI(false);
      banner.hidden = false;
      banner.className = "banner warn";
      banner.textContent =
        "Cannot reach status API. Is the server running?";
    });
})();
