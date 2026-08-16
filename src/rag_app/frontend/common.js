(() => {
  const DEV_KEY = "rag_dev";

  function isDev() {
    return localStorage.getItem(DEV_KEY) === "1";
  }

  function setDev(on) {
    localStorage.setItem(DEV_KEY, on ? "1" : "0");
    document.body.classList.toggle("dev", on);
  }

  function initDevMode() {
    document.body.classList.toggle("dev", isDev());
    document.addEventListener("keydown", (e) => {
      if (e.ctrlKey && e.shiftKey && e.key.toLowerCase() === "d") {
        e.preventDefault();
        setDev(!isDev());
      }
    });
    const btn = document.getElementById("devToggle");
    if (btn) {
      btn.addEventListener("click", () => setDev(!isDev()));
    }
  }

  function renderNav(active) {
    const el = document.getElementById("topnav");
    if (!el) return;
    el.innerHTML = `
      <div class="brand">
        <div class="name">LangGraph RAG</div>
        <div class="tag">Knowledge assistant · Retrieval · Evaluation</div>
      </div>
      <nav class="nav-links">
        <a href="/" class="${active === "home" ? "active" : ""}">Assistant</a>
        <a href="/knowledge" class="${active === "knowledge" ? "active" : ""}">Knowledge</a>
        <a href="/traces" class="${active === "traces" ? "active" : ""}">Traces</a>
        <a href="/evaluation" class="${active === "evaluation" ? "active" : ""}">Evaluation</a>
      </nav>
    `;
  }

  function renderFooter() {
    const el = document.getElementById("footer");
    if (!el) return;
    el.innerHTML = `
      <span>LangGraph RAG runtime</span>
      <button type="button" class="linkish" id="devToggle">Developer mode</button>
    `;
    initDevMode();
  }

  async function fetchStatus() {
    const res = await fetch("/api/status");
    return res.json();
  }

  async function updateSession(body) {
    const res = await fetch("/api/session", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || {}),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || res.statusText || "session update failed");
    }
    return data;
  }

  function connectChat(onEvent) {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws/chat`);
    ws.onmessage = (e) => {
      try {
        onEvent(JSON.parse(e.data));
      } catch (_) {
        /* ignore */
      }
    };
    return new Promise((resolve, reject) => {
      ws.onopen = () => resolve(ws);
      ws.onerror = () => reject(new Error("WebSocket connection failed"));
    });
  }

  window.RAGApp = {
    isDev,
    setDev,
    renderNav,
    renderFooter,
    fetchStatus,
    updateSession,
    connectChat,
  };
})();
