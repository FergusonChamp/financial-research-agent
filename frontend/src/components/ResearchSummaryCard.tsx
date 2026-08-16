import type { ResearchSnapshot } from "../types";
import "./ResearchSummaryCard.css";

export function ResearchSummaryCard({
  summary,
}: {
  summary: ResearchSnapshot["summary"];
}) {
  return (
    <div className="summary-card">
      <div className="summary-title gold">Research Summary</div>
      <div className="summary-grid">
        <div>
          <div className="k">Company</div>
          <div className="v">{summary.company}</div>
        </div>
        <div>
          <div className="k">Period</div>
          <div className="v mono">{summary.period}</div>
        </div>
        <div>
          <div className="k">Research Status</div>
          <div className="v">{summary.research_status}</div>
        </div>
        <div>
          <div className="k">Confidence</div>
          <div className="v mono confidence">{summary.confidence}%</div>
        </div>
      </div>
    </div>
  );
}
