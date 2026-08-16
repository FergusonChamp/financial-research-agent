import { AgentStatusStrip } from "./AgentStatusStrip";
import { NodeDetailPanel } from "./NodeDetailPanel";
import { ResearchGraph } from "./ResearchGraph";
import "./ResearchMonitor.css";

export function ResearchMonitor() {
  return (
    <div className="research-monitor">
      <AgentStatusStrip />
      <div className="monitor-label">Research Monitor · LangGraph Workflow</div>
      <ResearchGraph />
      <NodeDetailPanel />
    </div>
  );
}
