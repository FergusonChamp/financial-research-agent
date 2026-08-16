import { EMPTY_NODES, EMPTY_TASKS } from "../store/empty";
import { useWorkspaceStore } from "../store/workspaceStore";
import "./NodeDetailPanel.css";

export function NodeDetailPanel() {
  const selectedNodeId = useWorkspaceStore((s) => s.selectedNodeId);
  const nodes = useWorkspaceStore((s) => s.snapshot?.graph.nodes ?? EMPTY_NODES);
  const node = nodes.find((n) => n.id === selectedNodeId) || null;
  const planTasks = useWorkspaceStore((s) => s.snapshot?.plan.tasks ?? EMPTY_TASKS);

  if (!node) {
    return (
      <div className="node-detail empty muted">
        Select a workflow node to inspect task / I/O summaries.
      </div>
    );
  }

  const tasks =
    node.id === "planning" && planTasks.length
      ? planTasks
      : node.tasks || [];

  return (
    <div className="node-detail">
      <div className="node-detail-head">
        <div>
          <div className="kicker">Node Detail</div>
          <h3>{node.label}</h3>
        </div>
        <span className={`badge status-${node.status}`}>{node.status}</span>
      </div>

      <div className="io-block">
        <div className="io-label">Input Summary</div>
        <pre>{node.input_summary || "—"}</pre>
      </div>
      <div className="io-block">
        <div className="io-label">Output Summary</div>
        <pre>{node.output_summary || "—"}</pre>
      </div>

      {tasks.length > 0 ? (
        <div className="task-list">
          <div className="io-label">Research Plan Tasks</div>
          {tasks.map((t, i) => (
            <div key={t.id || i} className="task-row">
              <div className="task-idx mono">{i + 1}</div>
              <div className="task-body">
                <div className="task-title">{t.title}</div>
                <div className="task-meta muted mono">Status: {t.status}</div>
                {t.input_summary ? (
                  <div className="task-sum muted">In: {t.input_summary}</div>
                ) : null}
                {t.output_summary ? (
                  <div className="task-sum muted">Out: {t.output_summary}</div>
                ) : null}
              </div>
            </div>
          ))}
        </div>
      ) : null}
    </div>
  );
}
