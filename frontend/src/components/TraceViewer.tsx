import type { TimelineEvent } from "../types";
import "./TraceViewer.css";

export function TraceViewer({ event }: { event: TimelineEvent }) {
  return (
    <div className="trace-viewer">
      <div className="tv-title">{event.label || event.name}</div>
      <div className="tv-grid">
        <div>
          <div className="k">Duration</div>
          <div className="v mono">
            {event.duration_ms != null ? `${Math.round(event.duration_ms)} ms` : "—"}
          </div>
        </div>
        <div>
          <div className="k">Token</div>
          <div className="v mono">
            {event.token != null ? JSON.stringify(event.token) : "—"}
          </div>
        </div>
        <div>
          <div className="k">Tool</div>
          <div className="v mono">{event.tool || "—"}</div>
        </div>
        <div>
          <div className="k">Status</div>
          <div className="v mono">{event.status}</div>
        </div>
      </div>
      <div className="tv-block">
        <div className="k">Output Summary</div>
        <pre>{event.output_summary || "—"}</pre>
      </div>
      {event.input_summary ? (
        <div className="tv-block">
          <div className="k">Input Summary</div>
          <pre>{event.input_summary}</pre>
        </div>
      ) : null}
    </div>
  );
}
