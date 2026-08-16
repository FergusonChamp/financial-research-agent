import { EMPTY_CALCS } from "../store/empty";
import { useWorkspaceStore } from "../store/workspaceStore";
import { CalculationCard } from "./CalculationCard";
import "./CalculationPanel.css";

export function CalculationPanel() {
  const calcs = useWorkspaceStore((s) => s.snapshot?.calculations ?? EMPTY_CALCS);
  const selection = useWorkspaceStore((s) => s.selection);

  if (!calcs.length) {
    return <div className="panel-empty muted">No calculations yet.</div>;
  }

  const ordered = [...calcs].sort((a, b) => {
    if (a.id === selection.calculationId) return -1;
    if (b.id === selection.calculationId) return 1;
    return 0;
  });

  return (
    <div className="calculation-panel">
      {ordered.map((c) => (
        <CalculationCard key={c.id} calc={c} />
      ))}
    </div>
  );
}
