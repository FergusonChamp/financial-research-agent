import { useWorkspaceStore } from "../store/workspaceStore";
import type { BottomTab } from "../types";
import { CalculationPanel } from "./CalculationPanel";
import { EvaluationDashboard } from "./EvaluationDashboard";
import { EvidenceExplorer } from "./EvidenceExplorer";
import { TraceTimeline } from "./TraceTimeline";
import "./BottomTabs.css";

const TABS: Array<{ id: BottomTab; label: string }> = [
  { id: "evidence", label: "Evidence" },
  { id: "calculation", label: "Calculation" },
  { id: "trace", label: "Trace" },
  { id: "evaluation", label: "Evaluation" },
];

export function BottomTabs() {
  const tab = useWorkspaceStore((s) => s.bottomTab);
  const setBottomTab = useWorkspaceStore((s) => s.setBottomTab);
  const snap = useWorkspaceStore((s) => s.snapshot);

  const counts: Record<BottomTab, number | string> = {
    evidence: snap?.evidence.length ?? 0,
    calculation: snap?.calculations.length ?? 0,
    trace: snap?.timeline.length ?? 0,
    evaluation: snap?.evaluation?.failed_cases?.length ?? 0,
  };

  return (
    <div className="bottom-tabs">
      <div className="tab-bar">
        {TABS.map((t) => (
          <button
            key={t.id}
            type="button"
            className={`tab-btn ${tab === t.id ? "active" : ""}`}
            onClick={() => setBottomTab(t.id)}
          >
            {t.label}
            <span className="count mono">{counts[t.id]}</span>
          </button>
        ))}
      </div>
      <div className="tab-body">
        {tab === "evidence" ? <EvidenceExplorer /> : null}
        {tab === "calculation" ? <CalculationPanel /> : null}
        {tab === "trace" ? <TraceTimeline /> : null}
        {tab === "evaluation" ? <EvaluationDashboard /> : null}
      </div>
    </div>
  );
}
