import { EMPTY_EVIDENCE } from "../store/empty";
import { useWorkspaceStore } from "../store/workspaceStore";
import { EvidenceCard } from "./EvidenceCard";
import "./EvidenceExplorer.css";

export function EvidenceExplorer() {
  const evidence = useWorkspaceStore((s) => s.snapshot?.evidence ?? EMPTY_EVIDENCE);
  const selection = useWorkspaceStore((s) => s.selection);

  if (!evidence.length) {
    return <div className="panel-empty muted">Evidence ledger is empty.</div>;
  }

  const ordered = [...evidence].sort((a, b) => {
    if (a.id === selection.evidenceId) return -1;
    if (b.id === selection.evidenceId) return 1;
    return 0;
  });

  return (
    <div className="evidence-explorer">
      {ordered.map((ev) => (
        <EvidenceCard key={ev.id} evidence={ev} />
      ))}
    </div>
  );
}
