import { useState } from "react";
import { EMPTY_TIMELINE } from "../store/empty";
import { useWorkspaceStore } from "../store/workspaceStore";
import { TraceViewer } from "./TraceViewer";
import "./TraceTimeline.css";

export function TraceTimeline() {
  const timeline = useWorkspaceStore((s) => s.snapshot?.timeline ?? EMPTY_TIMELINE);
  const [activeIdx, setActiveIdx] = useState<number | null>(null);

  if (!timeline.length) {
    return <div className="panel-empty muted">Trace timeline will populate as nodes complete.</div>;
  }

  const active = activeIdx != null ? timeline[activeIdx] : null;

  return (
    <div className="trace-timeline-wrap">
      <div className="trace-timeline">
        {timeline.map((ev, idx) => (
          <button
            key={`${ev.name}-${idx}`}
            type="button"
            className={`trace-step status-${ev.status} ${activeIdx === idx ? "active" : ""}`}
            onClick={() => setActiveIdx(idx)}
          >
            <span className="t mono">{ev.t_label}</span>
            <span className="name">{ev.label || ev.name}</span>
            {ev.duration_ms != null ? (
              <span className="dur mono muted">{Math.round(ev.duration_ms)}ms</span>
            ) : null}
          </button>
        ))}
      </div>
      {active ? <TraceViewer event={active} /> : null}
    </div>
  );
}
