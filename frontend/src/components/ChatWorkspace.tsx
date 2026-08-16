import { useEffect, useRef, useState, type FormEvent } from "react";
import { connectResearchWs, fetchSnapshot, startResearch } from "../api/client";
import { useWorkspaceStore } from "../store/workspaceStore";
import type { ReportDTO, ResearchSnapshot } from "../types";
import { ReportViewer } from "./ReportViewer";
import { ResearchSummaryCard } from "./ResearchSummaryCard";
import "./ChatWorkspace.css";

export function ChatWorkspace() {
  const [query, setQuery] = useState("分析贵州茅台未来投资价值");
  const [busy, setBusy] = useState(false);
  const snapshot = useWorkspaceStore((s) => s.snapshot);
  const setSnapshot = useWorkspaceStore((s) => s.setSnapshot);
  const applyEvent = useWorkspaceStore((s) => s.applyEvent);
  const setError = useWorkspaceStore((s) => s.setError);
  const error = useWorkspaceStore((s) => s.error);
  const wsRef = useRef<WebSocket | null>(null);
  const pollRef = useRef<number | null>(null);
  const scrollerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    return () => {
      wsRef.current?.close();
      if (pollRef.current) window.clearInterval(pollRef.current);
    };
  }, []);

  useEffect(() => {
    scrollerRef.current?.scrollTo({ top: scrollerRef.current.scrollHeight, behavior: "smooth" });
  }, [snapshot?.chat.turns.length, snapshot?.status]);

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    const text = query.trim();
    if (!text || busy) return;
    setBusy(true);
    setError(null);
    wsRef.current?.close();
    if (pollRef.current) window.clearInterval(pollRef.current);

    try {
      const started = await startResearch(text);
      const snap = await fetchSnapshot(started.research_id);
      setSnapshot(snap);

      const stopPolling = () => {
        if (pollRef.current) {
          window.clearInterval(pollRef.current);
          pollRef.current = null;
        }
      };

      const ws = connectResearchWs(started.research_id, (event) => {
        applyEvent(event);
        if (event.type === "done" || event.type === "error") {
          setBusy(false);
          stopPolling();
        }
      });
      wsRef.current = ws;

      // WS + polling 双通道，断线或漏事件时 REST 回补
      pollRef.current = window.setInterval(async () => {
        try {
          const latest = await fetchSnapshot(started.research_id);
          setSnapshot(latest);
          if (["completed", "degraded", "failed"].includes(latest.status)) {
            setBusy(false);
            stopPolling();
          }
        } catch {
          /* ignore */
        }
      }, 1200);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      setBusy(false);
    }
  }

  const turns = snapshot?.chat.turns || [];

  return (
    <div className="chat-workspace">
      <div className="chat-scroll" ref={scrollerRef}>
        {turns.length === 0 ? (
          <div className="chat-empty">
            <div className="empty-title">Research Workspace</div>
            <p className="muted">
              Ask an investment research question. The agent plan, evidence, calculations and
              evaluation will stream into the monitor panels — not a chat-only transcript.
            </p>
          </div>
        ) : null}

        {turns.map((turn, idx) => {
          if (turn.role === "user") {
            const payload = turn.payload as { text?: string };
            return (
              <div key={`u-${idx}`} className="bubble user">
                <div className="bubble-role">USER QUERY</div>
                <div>{payload.text}</div>
              </div>
            );
          }
          if (turn.kind === "summary") {
            return (
              <ResearchSummaryCard
                key={`s-${idx}`}
                summary={turn.payload as ResearchSnapshot["summary"]}
              />
            );
          }
          if (turn.kind === "report") {
            return <ReportViewer key={`r-${idx}`} report={turn.payload as ReportDTO} />;
          }
          const payload = turn.payload as { text?: string };
          return (
            <div key={`a-${idx}`} className="bubble assistant">
              <div className="bubble-role">AGENT</div>
              <div>{payload.text}</div>
            </div>
          );
        })}

        {error ? <div className="chat-error">{error}</div> : null}
      </div>

      <form className="chat-input" onSubmit={onSubmit}>
        <textarea
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          rows={2}
          placeholder="e.g. 分析贵州茅台未来投资价值"
          disabled={busy}
        />
        <button type="submit" disabled={busy || !query.trim()}>
          {busy ? "Researching…" : "Run Research"}
        </button>
      </form>
    </div>
  );
}
