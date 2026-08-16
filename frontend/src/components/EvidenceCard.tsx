import type { EvidenceDTO } from "../types";
import { useWorkspaceStore } from "../store/workspaceStore";
import "./EvidenceCard.css";

export function EvidenceCard({ evidence }: { evidence: EvidenceDTO }) {
  const selection = useWorkspaceStore((s) => s.selection);
  const selectEvidence = useWorkspaceStore((s) => s.selectEvidence);
  const selectClaim = useWorkspaceStore((s) => s.selectClaim);
  const selectCalculation = useWorkspaceStore((s) => s.selectCalculation);
  const active = selection.evidenceId === evidence.id;

  return (
    <article
      className={`evidence-card ${active ? "selected" : ""}`}
      onClick={() => selectEvidence(evidence.id)}
    >
      <div className="ev-head">
        <span className="ev-id mono">Evidence #{evidence.id}</span>
        <span className="ev-type">{evidence.type}</span>
      </div>
      <div className="ev-grid">
        <div>
          <div className="k">Source</div>
          <div className="v">{evidence.source}</div>
        </div>
        <div>
          <div className="k">Period</div>
          <div className="v mono">{evidence.period || "—"}</div>
        </div>
        <div>
          <div className="k">Page</div>
          <div className="v mono">
            {evidence.page != null ? `p.${evidence.page}` : "—"}
            {evidence.section ? ` · ${evidence.section}` : ""}
          </div>
        </div>
        <div>
          <div className="k">Document</div>
          <div className="v">{evidence.document || "—"}</div>
        </div>
      </div>
      {evidence.url ? (
        <a
          className="ev-url mono"
          href={evidence.url}
          target="_blank"
          rel="noreferrer"
          onClick={(e) => e.stopPropagation()}
        >
          Open source{evidence.page != null ? ` · page ${evidence.page}` : ""}
        </a>
      ) : null}
      <div className="ev-content">{evidence.content}</div>
      <div className="ev-used">
        <span className="k">Used By</span>
        <div className="links">
          {evidence.used_by.calculation_ids.map((id) => (
            <button
              key={id}
              type="button"
              className="link-chip"
              onClick={(e) => {
                e.stopPropagation();
                selectCalculation(id);
              }}
            >
              Calc:{id}
            </button>
          ))}
          {evidence.used_by.claim_ids.map((id) => (
            <button
              key={id}
              type="button"
              className="link-chip"
              onClick={(e) => {
                e.stopPropagation();
                selectClaim(id);
              }}
            >
              Claim:{id}
            </button>
          ))}
          {!evidence.used_by.calculation_ids.length &&
          !evidence.used_by.claim_ids.length ? (
            <span className="muted">Not linked yet</span>
          ) : null}
        </div>
      </div>
    </article>
  );
}
