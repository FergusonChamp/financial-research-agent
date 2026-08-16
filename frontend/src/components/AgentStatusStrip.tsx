import { useWorkspaceStore } from "../store/workspaceStore";
import "./AgentStatusStrip.css";

export function AgentStatusStrip() {
  const snapshot = useWorkspaceStore((s) => s.snapshot);
  const status = snapshot?.status || "idle";
  const message = snapshot?.status_message || "Ready for research";
  const running = snapshot?.graph.nodes.find((n) => n.status === "running");

  return (
    <div className="agent-status-strip">
      <div className="strip-left">
        <span className={`live-badge status-${status}`}>
          {status === "running" ? "LIVE" : status.toUpperCase()}
        </span>
        <span className="strip-msg">{message}</span>
      </div>
      {running ? (
        <span className="running-node mono red">● {running.label}</span>
      ) : null}
    </div>
  );
}
