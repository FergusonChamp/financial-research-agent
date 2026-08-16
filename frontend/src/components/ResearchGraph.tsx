import { EMPTY_NODES } from "../store/empty";
import { useWorkspaceStore } from "../store/workspaceStore";
import type { GraphEdge, GraphNode, NodeStatus } from "../types";
import "./ResearchGraph.css";

function statusIcon(status: NodeStatus) {
  if (status === "done") return "●";
  if (status === "running") return "●";
  if (status === "failed") return "●";
  if (status === "degraded") return "●";
  if (status === "skipped") return "○";
  return "○";
}

function nodeKind(node: GraphNode): string {
  return (node as GraphNode & { kind?: string }).kind || "stage";
}

export function ResearchGraph() {
  const nodesIn = useWorkspaceStore((s) => s.snapshot?.graph.nodes ?? EMPTY_NODES);
  const edgesIn = useWorkspaceStore((s) => s.snapshot?.graph.edges ?? []);
  const selectNode = useWorkspaceStore((s) => s.selectNode);
  const selectedNodeId = useWorkspaceStore((s) => s.selectedNodeId);

  if (!nodesIn.length) {
    return (
      <div className="graph-empty muted">
        Workflow graph will appear when research starts.
      </div>
    );
  }

  const stages = [...nodesIn]
    .filter((n) => nodeKind(n) === "stage")
    .sort((a, b) => a.order - b.order);
  const tasks = [...nodesIn]
    .filter((n) => nodeKind(n) === "task")
    .sort((a, b) => a.order - b.order);
  const stageIds = new Set(stages.map((n) => n.id));
  const taskEdges = (edgesIn as GraphEdge[]).filter(
    (e) => !stageIds.has(e.source) || !stageIds.has(e.target)
  );

  return (
    <div className="research-graph">
      {stages.length ? (
        <div className="graph-section">
          <div className="graph-section-title">Overview Stages</div>
          <div className="pipeline">
            {stages.map((node, idx) => (
              <div key={node.id} className="pipeline-item">
                <NodeButton
                  node={node}
                  selected={selectedNodeId === node.id}
                  onSelect={selectNode}
                />
                {idx < stages.length - 1 ? (
                  <div className="pipeline-edge" aria-hidden />
                ) : null}
              </div>
            ))}
          </div>
        </div>
      ) : null}

      {tasks.length ? (
        <div className="graph-section">
          <div className="graph-section-title">Execution DAG (plan.tasks)</div>
          <div className="dag-grid">
            {tasks.map((node) => {
              const deps = (node as GraphNode & { depends?: string[] }).depends ?? [];
              const inbound = taskEdges.filter((e) => e.target === node.id);
              return (
                <div key={node.id} className="dag-card-wrap">
                  {inbound.length || deps.length ? (
                    <div className="dag-deps muted mono">
                      ← {(inbound.map((e) => e.source).length
                        ? inbound.map((e) => e.source)
                        : deps
                      ).join(", ")}
                    </div>
                  ) : (
                    <div className="dag-deps muted mono">← planning</div>
                  )}
                  <NodeButton
                    node={node}
                    selected={selectedNodeId === node.id}
                    onSelect={selectNode}
                  />
                </div>
              );
            })}
          </div>
        </div>
      ) : null}
    </div>
  );
}

function NodeButton({
  node,
  selected,
  onSelect,
}: {
  node: GraphNode;
  selected: boolean;
  onSelect: (id: string) => void;
}) {
  return (
    <button
      type="button"
      className={`pipeline-node status-${node.status} ${selected ? "is-selected" : ""}`}
      onClick={() => onSelect(node.id)}
    >
      <span className="pipe-icon">{statusIcon(node.status)}</span>
      <span className="pipe-label">{node.label}</span>
      <span className="pipe-status mono">{node.status.toUpperCase()}</span>
    </button>
  );
}
