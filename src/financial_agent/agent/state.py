"""FinancialAgentState：扩展 BaseAgentState。"""

from __future__ import annotations

from typing import Any

from agent_base.graph.state import AgentState


class FinancialAgentState(AgentState, total=False):
    """Plan-Execute 金融研究图状态。"""

    intent: dict[str, Any]
    requirement: dict[str, Any]
    requirement_schema: dict[str, Any]
    research_framework: dict[str, Any]
    capability_plan: dict[str, Any]
    research_procedure: dict[str, Any]
    entity: dict[str, Any]
    compare_entities: list[dict[str, Any]]
    analysis_period: dict[str, Any]
    # Phase1：Memory/Tools/RAG 经 Context 注入，不再使用独立 memory_summary 节点字段
    context: dict[str, Any]
    plan: dict[str, Any]
    task_status: dict[str, str]
    current_task_id: str | None
    evidence_ledger: list[dict[str, Any]]
    calculations: list[dict[str, Any]]
    claims: list[dict[str, Any]]
    peer_matrices: list[dict[str, Any]]
    facts: list[dict[str, Any]]
    fact_conflicts: list[dict[str, Any]]
    analysis_signals: list[dict[str, Any]]
    scenarios: list[dict[str, Any]]
    signal_limitations: list[str]
    evidence_annotations: list[dict[str, Any]]
    research_drivers: list[dict[str, Any]]
    research_thesis: dict[str, Any] | None
    counter_check: dict[str, Any] | None
    report: dict[str, Any] | None
    verification: dict[str, Any] | None
    retry_count: int
    replan_count: int
    unanswered_aspects: list[str]
    warnings: list[str]
    trace_id: str
    final_answer: str | None
    gate_action: str | None
    run_status: str | None  # completed | degraded | failed
    entity_error: str | None
    node_domain_status: dict[str, str]
    # LLM-first 意图方案与 Gate replan 建议
    intent_solution: dict[str, Any]
    needs_research: bool
    replan_advice: dict[str, Any]
