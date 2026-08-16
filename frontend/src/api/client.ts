import type { ResearchSnapshot } from "../types";

const jsonHeaders = { "Content-Type": "application/json" };

const SESSION_KEY = "fra_session_id";

export function getOrCreateSessionId(): string {
  try {
    const existing = window.localStorage.getItem(SESSION_KEY);
    if (existing) return existing;
    const id =
      typeof crypto !== "undefined" && "randomUUID" in crypto
        ? crypto.randomUUID()
        : `sess-${Date.now()}`;
    window.localStorage.setItem(SESSION_KEY, id);
    return id;
  } catch {
    return `sess-${Date.now()}`;
  }
}

export async function startResearch(query: string, period?: string) {
  const session_id = getOrCreateSessionId();
  const res = await fetch("/api/research", {
    method: "POST",
    headers: jsonHeaders,
    body: JSON.stringify({
      query,
      period: period || undefined,
      session_id,
      workspace_id: "default",
    }),
  });
  if (!res.ok) {
    throw new Error(`start research failed: ${res.status}`);
  }
  const data = (await res.json()) as {
    research_id: string;
    session_id?: string;
    trace_id: string | null;
    status: string;
  };
  if (data.session_id) {
    try {
      window.localStorage.setItem(SESSION_KEY, data.session_id);
    } catch {
      /* ignore */
    }
  }
  return data;
}

export async function fetchSnapshot(researchId: string): Promise<ResearchSnapshot> {
  const res = await fetch(`/api/research/${researchId}`);
  if (!res.ok) {
    throw new Error(`fetch snapshot failed: ${res.status}`);
  }
  return (await res.json()) as ResearchSnapshot;
}

export function connectResearchWs(
  researchId: string,
  onEvent: (event: Record<string, unknown>) => void,
): WebSocket {
  const proto = window.location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${window.location.host}/ws/research?id=${researchId}`);
  ws.onmessage = (ev) => {
    try {
      onEvent(JSON.parse(ev.data) as Record<string, unknown>);
    } catch {
      /* ignore */
    }
  };
  return ws;
}
