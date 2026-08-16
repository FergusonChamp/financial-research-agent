import { useWorkspaceStore } from "../store/workspaceStore";
import "./EvaluationDashboard.css";

const METRIC_LABELS: Record<string, string> = {
  task_completion: "Task Completion",
  evidence_coverage: "Evidence Coverage",
  citation_completeness: "Citation Completeness (link)",
  calculation_link_accuracy: "Calculation Link Accuracy",
  calculation_value_accuracy: "Calculation Value Accuracy",
  research_correctness_proxy: "Research Correctness Proxy",
};

export function EvaluationDashboard() {
  const evaluation = useWorkspaceStore((s) => s.snapshot?.evaluation);
  const selectClaim = useWorkspaceStore((s) => s.selectClaim);

  if (!evaluation) {
    return <div className="panel-empty muted">Evaluation will appear after verification.</div>;
  }

  const metrics = evaluation.metrics || {
    task_completion: 0,
    evidence_coverage: 0,
    citation_completeness: 0,
    calculation_link_accuracy: 0,
  };

  return (
    <div className="eval-dashboard">
      <div className="eval-metrics">
        <div className="eval-title">Evaluation</div>
        {Object.entries(METRIC_LABELS).map(([key, label]) => {
          const value = Number((metrics as Record<string, number>)[key] || 0);
          return (
            <div key={key} className="metric-row">
              <div className="metric-head">
                <span>{label}</span>
                <span className="mono">{value.toFixed(0)}%</span>
              </div>
              <div className="bar-track">
                <div
                  className={`bar-fill ${value >= 90 ? "ok" : value >= 70 ? "mid" : "low"}`}
                  style={{ width: `${Math.max(0, Math.min(100, value))}%` }}
                />
              </div>
            </div>
          );
        })}
        {evaluation.passed != null ? (
          <div className={`gate ${evaluation.passed ? "ok" : "fail"}`}>
            Verification: {evaluation.passed ? "Passed" : "Failed"}
            {evaluation.gate_action ? ` · ${evaluation.gate_action}` : ""}
          </div>
        ) : null}
      </div>

      <div className="eval-failures">
        <div className="eval-title">Failed Cases</div>
        {!evaluation.failed_cases?.length ? (
          <div className="muted" style={{ fontSize: 12 }}>
            No failed cases.
          </div>
        ) : (
          evaluation.failed_cases.map((fc, idx) => (
            <button
              key={idx}
              type="button"
              className="fail-card"
              onClick={() => fc.claim_id && selectClaim(fc.claim_id)}
            >
              <div className="fail-label">Failed Claim</div>
              <div className="fail-claim">"{fc.claim}"</div>
              <div className="fail-meta">
                <span>Reason: {fc.reason}</span>
                <span className="action">Action: {fc.action}</span>
              </div>
            </button>
          ))
        )}
      </div>
    </div>
  );
}
