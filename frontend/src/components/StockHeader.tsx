import { useWorkspaceStore } from "../store/workspaceStore";
import "./StockHeader.css";

export function StockHeader() {
  const snapshot = useWorkspaceStore((s) => s.snapshot);
  const entity = snapshot?.entity;
  const period = snapshot?.period;
  const status = snapshot?.status;
  const message = snapshot?.status_message;

  return (
    <header className="stock-header">
      <div className="brand-block">
        <div className="brand-mark">FRA</div>
        <div>
          <div className="brand-title">Financial Research Agent</div>
          <div className="brand-sub muted">Investment Research Workspace</div>
        </div>
      </div>

      <div className="entity-block">
        <div className="ticker mono">
          {entity?.ticker || "— — — — —"}
        </div>
        <div className="entity-meta">
          <span className="entity-name">{entity?.name || "Awaiting research target"}</span>
          {entity?.industry ? <span className="pill">{entity.industry}</span> : null}
          <span className="pill gold-pill">{period?.label || "Period —"}</span>
        </div>
      </div>

      <div className="status-block">
        <div className={`status-dot status-${status || "idle"}`} />
        <div>
          <div className="status-label mono">
            {status === "running"
              ? "RESEARCHING"
              : status === "completed"
                ? "COMPLETED"
                : status === "degraded"
                  ? "DEGRADED"
                  : status === "failed"
                    ? "FAILED"
                    : "READY"}
          </div>
          <div className="status-msg muted">{message || "Enter a research query to begin"}</div>
        </div>
      </div>
    </header>
  );
}
