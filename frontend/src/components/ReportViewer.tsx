import { EMPTY_CLAIMS } from "../store/empty";
import { useWorkspaceStore } from "../store/workspaceStore";
import type { ReportDTO } from "../types";
import "./ReportViewer.css";

export function ReportViewer({ report }: { report: ReportDTO }) {
  const selection = useWorkspaceStore((s) => s.selection);
  const selectSection = useWorkspaceStore((s) => s.selectSection);
  const selectClaim = useWorkspaceStore((s) => s.selectClaim);
  const claims = useWorkspaceStore((s) => s.snapshot?.claims ?? EMPTY_CLAIMS);

  return (
    <div className="report-viewer">
      <div className="report-header">
        <div>
          <div className="report-kicker gold">Structured Report</div>
          <h2>{report.title}</h2>
        </div>
        <div className="report-meta mono muted">
          {report.entity}
          {report.period ? ` · ${report.period}` : ""}
          {report.as_of_date ? ` · as of ${report.as_of_date}` : ""}
        </div>
      </div>

      {report.executive_summary ? (
        <p className="exec-summary">{report.executive_summary}</p>
      ) : null}

      <div className="section-list">
        {report.sections.map((section) => {
          const active = selection.sectionId === section.id;
          const sectionClaims = claims.filter((c) => section.claim_ids.includes(c.id));
          return (
            <article
              key={section.id}
              className={`report-section ${active ? "selected" : ""}`}
              onClick={() => selectSection(section.id)}
            >
              <div className="section-top">
                <h3>{section.title}</h3>
                <div className="section-stats">
                  <span className={`conf conf-${section.confidence.toLowerCase()}`}>
                    Confidence: {section.confidence}
                  </span>
                  <span>Evidence: {section.evidence_count}</span>
                  <span>Calculations: {section.calculation_count}</span>
                </div>
              </div>
              {section.content ? <p className="section-body">{section.content}</p> : (
                <p className="section-body muted">No content for this section yet.</p>
              )}
              {sectionClaims.length > 0 ? (
                <div className="claim-chips">
                  {sectionClaims.map((claim) => (
                    <button
                      key={claim.id}
                      type="button"
                      className={`claim-chip ${selection.claimId === claim.id ? "active" : ""}`}
                      onClick={(e) => {
                        e.stopPropagation();
                        selectClaim(claim.id);
                      }}
                    >
                      {claim.text}
                    </button>
                  ))}
                </div>
              ) : null}
            </article>
          );
        })}
      </div>
    </div>
  );
}
