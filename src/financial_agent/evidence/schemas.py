"""证据、计算、Claim 与报告的领域 Schema。"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, model_validator


class TaskType(StrEnum):
    RETRIEVAL = "retrieval"
    CALCULATION = "calculation"
    ANALYSIS = "analysis"
    RESEARCH = "research"
    FINANCIAL_ANALYSIS = "financial_analysis"
    VALUATION = "valuation"


class TaskStatus(StrEnum):
    PENDING = "pending"
    READY = "ready"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"
    BLOCKED = "blocked"


class DateRange(BaseModel):
    start: str | None = None
    end: str | None = None
    label: str | None = None
    horizon: str | None = None


class EntityRef(BaseModel):
    name: str
    ticker: str | None = None
    industry: str | None = None
    aliases: list[str] = Field(default_factory=list)
    market: str | None = None


class ResearchRequirement(BaseModel):
    """可审计的研究数据需求；与旧 ResearchRequirements 开关并行兼容。"""

    entities: list[EntityRef] = Field(default_factory=list)
    tickers: list[str] = Field(default_factory=list)
    topics: list[str] = Field(default_factory=list)
    required_metrics: list[str] = Field(default_factory=list)
    periods: list[str] = Field(default_factory=list)
    comparison_dimensions: list[str] = Field(default_factory=list)
    required_sources: list[str] = Field(default_factory=list)


class ResearchIntent(BaseModel):
    kind: str = "single_company_research"
    goal: str = ""
    focus_areas: list[str] = Field(default_factory=list)
    compare_entities: list[EntityRef] = Field(default_factory=list)
    requirement: ResearchRequirement | None = None


class MemorySummary(BaseModel):
    current_entity: str | None = None
    current_period: str | None = None
    recent_task_ids: list[str] = Field(default_factory=list)
    preferences: list[str] = Field(default_factory=list)
    preferred_metrics: list[str] = Field(default_factory=list)


class ResearchRequirements(BaseModel):
    need_financial_statement: bool = False
    need_valuation: bool = False
    need_industry_analysis: bool = False
    need_competitor_analysis: bool = False
    need_news: bool = False


class ResearchIntentDetail(BaseModel):
    type: str = "single_company_research"
    goal: str = ""
    question_type: str = ""
    focus_area: list[str] = Field(default_factory=list)


class ResearchConstraints(BaseModel):
    user_preferences: list[str] = Field(default_factory=list)
    answer_format: str = ""


class ResearchIntentContext(BaseModel):
    """resolve_intent_entity 的主产物：完整研究意图上下文。"""

    original_query: str = ""
    intent: ResearchIntentDetail = Field(default_factory=ResearchIntentDetail)
    entities: list[EntityRef] = Field(default_factory=list)
    compare_entities: list[EntityRef] = Field(default_factory=list)
    analysis_period: DateRange = Field(default_factory=DateRange)
    research_requirements: ResearchRequirements = Field(
        default_factory=ResearchRequirements
    )
    requirement: ResearchRequirement = Field(default_factory=ResearchRequirement)
    constraints: ResearchConstraints = Field(default_factory=ResearchConstraints)
    research_framework: dict[str, Any] = Field(default_factory=dict)
    requirement_schema: dict[str, Any] = Field(default_factory=dict)
    capability_plan: dict[str, Any] = Field(default_factory=dict)
    research_procedure: dict[str, Any] = Field(default_factory=dict)


class AgentContext(BaseModel):
    """节点间共享的 Context 总线（Memory/Tools/RAG 注入点）。"""

    intent_context: ResearchIntentContext | dict[str, Any] = Field(
        default_factory=ResearchIntentContext
    )
    memory_context: dict[str, Any] = Field(default_factory=dict)
    tool_context: dict[str, Any] = Field(default_factory=dict)
    retrieval_context: dict[str, Any] = Field(default_factory=dict)
    execution_context: dict[str, Any] = Field(default_factory=dict)


class ResearchTask(BaseModel):
    id: str
    type: TaskType
    goal: str
    depends: list[str] = Field(default_factory=list)
    required_tools: list[str] = Field(default_factory=list)
    metrics: list[str] = Field(default_factory=list)
    retrieval_filters: dict[str, Any] = Field(default_factory=dict)
    completion_criteria: list[str] = Field(default_factory=list)
    method: str | None = None
    # Capability Mapping
    requirement_ids: list[str] = Field(default_factory=list)
    capability_id: str | None = None
    executor: str | None = None
    # Research Procedure
    procedure_step_id: str | None = None
    produces: list[str] = Field(default_factory=list)
    # Phase1 Context-driven 扩展（与 id/goal/depends 双向兼容）
    task_id: str | None = None
    objective: str | None = None
    dependencies: list[str] = Field(default_factory=list)
    required_rag: list[str] = Field(default_factory=list)
    input_context: dict[str, Any] = Field(default_factory=dict)
    expected_output: list[str] = Field(default_factory=list)
    priority: int = 0

    @model_validator(mode="after")
    def _sync_compat_fields(self) -> ResearchTask:
        if not self.task_id:
            self.task_id = self.id
        if not self.objective:
            self.objective = self.goal
        if not self.dependencies and self.depends:
            self.dependencies = list(self.depends)
        elif not self.depends and self.dependencies:
            self.depends = list(self.dependencies)
        if not self.expected_output and self.metrics:
            self.expected_output = list(self.metrics)
        return self


class ResearchPlan(BaseModel):
    entity: str
    ticker: str | None = None
    period: str | None = None
    analysis_period: DateRange | None = None
    compare_entities: list[EntityRef] = Field(default_factory=list)
    requirement: ResearchRequirement | None = None
    required_information: list[str] = Field(default_factory=list)
    tasks: list[ResearchTask] = Field(default_factory=list)
    execution_order: list[str] = Field(default_factory=list)
    capability_plan: dict[str, Any] = Field(default_factory=dict)
    research_procedure: dict[str, Any] = Field(default_factory=dict)


class Evidence(BaseModel):
    id: str
    source: str
    document: str
    page: str | int | None = None
    date: str | None = None
    period: str | None = None
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    score: float | None = None


class CalculationResult(BaseModel):
    id: str
    metric: str
    inputs: dict[str, Any] = Field(default_factory=dict)
    formula: str
    value: float
    unit: str = ""
    period: str | None = None
    currency: str | None = None
    source_evidence_ids: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Claim(BaseModel):
    id: str
    text: str
    evidence_ids: list[str] = Field(default_factory=list)
    calculation_ids: list[str] = Field(default_factory=list)
    confidence: float = 0.5
    claim_type: str = "text"
    metadata: dict[str, Any] = Field(default_factory=dict)


class FinancialTrendPoint(BaseModel):
    period: str
    value: float
    unit: str = ""
    evidence_id: str | None = None
    calculation_id: str | None = None


class FinancialTrend(BaseModel):
    metric: str
    points: list[FinancialTrendPoint] = Field(default_factory=list)
    calculation_ids: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)


class RiskFinding(BaseModel):
    title: str
    detail: str = ""
    evidence_ids: list[str] = Field(default_factory=list)
    severity: str = "medium"


class ValuationComparison(BaseModel):
    metric: str
    company_value: float | None = None
    peer_median: float | None = None
    percentile: float | None = None
    as_of_date: str | None = None
    source_evidence_ids: list[str] = Field(default_factory=list)
    calculation_ids: list[str] = Field(default_factory=list)


class ReportSection(BaseModel):
    """强类型报告章节；兼容 dict 序列化。"""

    id: str | None = None
    title: str
    content: str = ""
    claims: list[str] = Field(default_factory=list)
    kind: str | None = None  # answer|business|competition|financial|valuation|risk|conclusion
    trends: list[FinancialTrend] = Field(default_factory=list)
    risks: list[RiskFinding] = Field(default_factory=list)
    valuation: list[ValuationComparison] = Field(default_factory=list)


class ConfidenceBreakdown(BaseModel):
    evidence_relevance: float = 0.0
    data_completeness: float = 0.0
    calculation_coverage: float = 0.0
    verification_severity: float = 0.0  # 0=无问题 1=严重
    score: float = 0.0
    level: str = "Low"  # High|Medium|Low


class ResearchReport(BaseModel):
    title: str
    entity: str
    period: str | None = None
    executive_summary: str
    sections: list[ReportSection] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    calculation_ids: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    unanswered_aspects: list[str] = Field(default_factory=list)
    as_of_date: str | None = None
    status: str = "complete"  # complete | degraded
    degradation_reasons: list[str] = Field(default_factory=list)
    confidence: float = 0.0
    confidence_breakdown: ConfidenceBreakdown | None = None
    trends: list[FinancialTrend] = Field(default_factory=list)
    valuation_comparisons: list[ValuationComparison] = Field(default_factory=list)


class VerificationIssue(BaseModel):
    code: str
    message: str
    claim_id: str | None = None
    retryable: bool = False
    suggested_task_id: str | None = None
    severity: str = "error"  # error | warning


class VerificationResult(BaseModel):
    passed: bool
    issues: list[VerificationIssue] = Field(default_factory=list)
    retryable_task_ids: list[str] = Field(default_factory=list)
    warning_codes: list[str] = Field(default_factory=list)


class PeerMetricRow(BaseModel):
    """单个主体、单一期间和口径的同行指标行。"""

    ticker: str
    company: str
    metric: str
    period: str | None = None
    value: float | None = None
    unit: str = ""
    currency: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    calculation_ids: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class PeerComparisonMatrix(BaseModel):
    """同行比较矩阵；lineage 暂由 Evidence/Calculation ID 表达。"""

    id: str
    topic: str = "peer_comparison"
    rows: list[PeerMetricRow] = Field(default_factory=list)
    tickers: list[str] = Field(default_factory=list)
    metrics: list[str] = Field(default_factory=list)
    period_basis: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    calculation_ids: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class TaskResult(BaseModel):
    task_id: str
    success: bool
    evidence: list[Evidence] = Field(default_factory=list)
    calculations: list[CalculationResult] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)
    peer_matrices: list[PeerComparisonMatrix] = Field(default_factory=list)
    error: str | None = None
    warnings: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class AnalysisSignal(BaseModel):
    """确定性分析信号：可验证视角，非投资结论。"""

    id: str
    domain: str  # growth|profitability|valuation|risk|peer
    name: str
    label: str
    confidence: float = 0.5
    drivers: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    inputs: dict[str, Any] = Field(default_factory=dict)
    fact_ids: list[str] = Field(default_factory=list)
    calculation_ids: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    method: str = "rule_v1"
    metadata: dict[str, Any] = Field(default_factory=dict)


class ResearchDriver(BaseModel):
    """研究驱动：Signal → Driver → Mechanism → Impact（解释链，非预测）。"""

    id: str
    signal_id: str | None = None
    signal_name: str = ""
    driver: str
    mechanism: str = ""
    impact: str = ""
    evidence_ids: list[str] = Field(default_factory=list)
    confidence: float = 0.5
    method: str = "rule_v1"
    metadata: dict[str, Any] = Field(default_factory=dict)


class ResearchScenario(BaseModel):
    """情景展望：条件假设区间，非点预测/买卖建议。"""

    id: str
    name: str  # bull|base|bear
    horizon: str = "3y"
    assumptions: list[str] = Field(default_factory=list)
    implied_metrics: dict[str, Any] = Field(default_factory=dict)
    supporting_signal_ids: list[str] = Field(default_factory=list)
    drivers: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
