export type RunStatus = "queued" | "running" | "completed" | "degraded" | "failed";

export type NodeStatus =
  | "pending"
  | "running"
  | "done"
  | "failed"
  | "skipped"
  | "degraded";

export interface EntityDTO {
  ticker?: string | null;
  name?: string | null;
  industry?: string | null;
}

export interface PeriodDTO {
  start?: string | null;
  end?: string | null;
  label?: string | null;
}

export interface GraphNode {
  id: string;
  label: string;
  status: NodeStatus;
  order: number;
  kind?: "stage" | "task" | string;
  type?: string;
  depends?: string[];
  input_summary?: string;
  output_summary?: string;
  tasks?: PlanTask[];
}

export interface GraphEdge {
  id: string;
  source: string;
  target: string;
}

export interface PlanTask {
  id: string;
  title: string;
  type?: string;
  status: string;
  depends?: string[];
  metrics?: string[];
  input_summary?: string;
  output_summary?: string;
}

export interface EvidenceDTO {
  id: string;
  source: string;
  document: string;
  type: string;
  period: string;
  page?: number | string | null;
  section?: string | null;
  topic?: string | null;
  content: string;
  score?: number | null;
  url?: string | null;
  used_by: {
    calculation_ids: string[];
    claim_ids: string[];
  };
}

export interface CalculationDTO {
  id: string;
  name: string;
  metric: string;
  inputs: Array<{ label: string; value: unknown }>;
  result: number | string | null;
  unit: string;
  formula: string;
  period?: string | null;
  evidence_ids: string[];
  claim_ids: string[];
  trend?: "up" | "down";
}

export interface ClaimDTO {
  id: string;
  text: string;
  evidence_ids: string[];
  calculation_ids: string[];
  confidence: number;
  claim_type: string;
  section_id?: string | null;
}

export interface ReportSection {
  id: string;
  title: string;
  content: string;
  claim_ids: string[];
  confidence: string;
  confidence_score: number;
  evidence_count: number;
  calculation_count: number;
  evidence_ids: string[];
  calculation_ids: string[];
}

export interface ReportDTO {
  title: string;
  entity: string;
  period?: string | null;
  executive_summary: string;
  sections: ReportSection[];
  limitations: string[];
  as_of_date?: string | null;
}

export interface EvaluationDTO {
  metrics: {
    task_completion: number;
    evidence_coverage: number;
    citation_completeness: number;
    calculation_link_accuracy: number;
    calculation_value_accuracy?: number;
    research_correctness_proxy?: number;
  };
  passed?: boolean | null;
  failed_cases: Array<{
    claim_id?: string | null;
    claim: string;
    reason: string;
    code?: string;
    action: string;
  }>;
  gate_action?: string | null;
}

export interface TimelineEvent {
  span_id?: string;
  name: string;
  label: string;
  t_rel: number;
  t_label: string;
  duration_ms?: number | null;
  status: string;
  token?: unknown;
  tool?: string | null;
  input_summary?: string;
  output_summary?: string;
  error?: string | null;
}

export interface ChatTurn {
  role: "user" | "assistant";
  kind: "text" | "summary" | "report";
  payload: unknown;
}

export interface ResearchSnapshot {
  research_id: string;
  trace_id: string;
  status: RunStatus;
  status_message: string;
  query: string;
  entity: EntityDTO;
  period: PeriodDTO;
  chat: { turns: ChatTurn[] };
  summary: {
    company: string;
    period: string;
    research_status: string;
    confidence: number;
  };
  graph: { nodes: GraphNode[]; edges: GraphEdge[] };
  plan: {
    entity?: string;
    ticker?: string;
    period?: string;
    tasks: PlanTask[];
    execution_order: string[];
  };
  evidence: EvidenceDTO[];
  calculations: CalculationDTO[];
  claims: ClaimDTO[];
  report: ReportDTO | null;
  evaluation: EvaluationDTO;
  timeline: TimelineEvent[];
  indexes?: {
    claim_to_evidence: Record<string, string[]>;
    claim_to_calculation: Record<string, string[]>;
    claim_to_section: Record<string, string | null | undefined>;
    evidence_to_claims: Record<string, string[]>;
    calculation_to_claims: Record<string, string[]>;
  };
}

export type BottomTab = "evidence" | "calculation" | "trace" | "evaluation";

export interface SelectionState {
  claimId?: string | null;
  evidenceId?: string | null;
  calculationId?: string | null;
  sectionId?: string | null;
  nodeId?: string | null;
}
