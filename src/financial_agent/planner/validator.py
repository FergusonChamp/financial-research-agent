"""ResearchPlan 确定性校验与能力契约规范化。"""

from __future__ import annotations

from typing import Literal

from financial_agent.evidence.schemas import ResearchPlan, ResearchTask, TaskType
from financial_agent.executor.capabilities import (
    CAPABILITIES,
    DEFAULT_FINANCIAL_METRICS,
    DEFAULT_VALUATION_METRICS,
    normalize_metrics,
)

ALLOWED_TASK_TYPES = set(CAPABILITIES.keys())

DEFAULT_TOOL_WHITELIST = {
    "company_resolver",
    "financial_data",
    "financial_calculator",
    "financial_retrieval",
}

OverflowMode = Literal["truncate", "raise"]

# 裁剪时越高越优先保留
_PRIORITY_IDS: dict[str, int] = {
    "financial_report": 100,
    "financial_metrics": 90,
    "valuation": 80,
    "competition_research": 70,
    "business_quality_research": 60,
    "risk_research": 55,
    "bank_metrics_gap": 50,
}


class PlanValidationError(ValueError):
    """计划校验失败。"""


def task_priority(task: ResearchTask) -> int:
    tid = task.id or ""
    if tid in _PRIORITY_IDS:
        return _PRIORITY_IDS[tid]
    if tid.startswith("financial_report_"):
        return 85
    if tid.startswith("gap_valuation") or tid == "gap_valuation":
        return 45
    if tid.startswith("gap_fin_metrics"):
        return 40
    if tid.startswith("gap_fin_docs"):
        return 35
    if tid.startswith("gap_"):
        return 20
    if task.type == TaskType.VALUATION:
        return 75
    if task.type in {TaskType.CALCULATION, TaskType.FINANCIAL_ANALYSIS}:
        return 65
    if task.type in {TaskType.RETRIEVAL, TaskType.RESEARCH}:
        return 30
    return 10


def trim_plan_to_max(plan: ResearchPlan, max_tasks: int) -> list[str]:
    """按优先级裁剪 tasks 至 max_tasks；返回被移除的 task id。"""
    if max_tasks < 1:
        raise PlanValidationError("max_tasks 必须 >= 1")
    if len(plan.tasks) <= max_tasks:
        return []

    ranked = sorted(
        plan.tasks,
        key=lambda t: (-task_priority(t), t.id or ""),
    )
    kept = ranked[:max_tasks]
    kept_ids = {t.id for t in kept}
    removed = [t.id for t in plan.tasks if t.id not in kept_ids]

    # 保持相对稳定顺序：原顺序过滤
    plan.tasks = [t for t in plan.tasks if t.id in kept_ids]
    for task in plan.tasks:
        task.depends = [d for d in (task.depends or []) if d in kept_ids]
        if task.dependencies is not None:
            task.dependencies = list(task.depends)
    plan.execution_order = []
    return removed


def validate_plan(
    plan: ResearchPlan,
    *,
    max_tasks: int = 12,
    tool_whitelist: set[str] | None = None,
    on_overflow: OverflowMode = "truncate",
) -> ResearchPlan:
    """校验并规范化计划；超限默认裁剪，可选 raise。"""
    whitelist = tool_whitelist or DEFAULT_TOOL_WHITELIST
    if not plan.entity or not str(plan.entity).strip():
        raise PlanValidationError("plan.entity 不能为空")
    if not plan.tasks:
        raise PlanValidationError("plan.tasks 不能为空")

    if len(plan.tasks) > max_tasks:
        if on_overflow == "raise":
            raise PlanValidationError(f"任务数超过上限 {max_tasks}")
        removed = trim_plan_to_max(plan, max_tasks)
        # 通过 required_information 挂裁剪痕迹，供上层 warnings 使用
        note = f"task_budget_trimmed:{','.join(removed)}"
        info = list(plan.required_information or [])
        if note not in info:
            info.append(note)
        plan.required_information = info

    # period 规范化：允许 LLM 输出 dict
    if isinstance(plan.period, dict):  # type: ignore[unreachable]
        label = plan.period.get("label") or (
            f"{plan.period.get('start')}-{plan.period.get('end')}"
        )
        plan.period = str(label)

    ids = [t.id for t in plan.tasks]
    if len(ids) != len(set(ids)):
        raise PlanValidationError("task.id 必须唯一")

    id_set = set(ids)
    for task in plan.tasks:
        if task.type not in ALLOWED_TASK_TYPES:
            raise PlanValidationError(f"不支持的任务类型: {task.type}")
        if isinstance(task.completion_criteria, dict):  # type: ignore[unreachable]
            task.completion_criteria = [
                f"{k}:{v}" for k, v in task.completion_criteria.items()
            ]
        elif task.completion_criteria and not isinstance(
            task.completion_criteria, list
        ):
            task.completion_criteria = [str(task.completion_criteria)]

        if task.type in {
            TaskType.CALCULATION,
            TaskType.FINANCIAL_ANALYSIS,
            TaskType.VALUATION,
        }:
            fb = (
                DEFAULT_VALUATION_METRICS
                if task.type == TaskType.VALUATION
                else DEFAULT_FINANCIAL_METRICS
            )
            normalized, unsupported = normalize_metrics(
                task.metrics, task_type=task.type, fallback=fb
            )
            task.metrics = normalized
            if unsupported and not normalized:
                raise PlanValidationError(
                    f"任务 {task.id} metrics 全部不受支持: {unsupported}"
                )

        spec = CAPABILITIES.get(task.type)
        if spec and not task.required_tools and spec.required_tools:
            task.required_tools = sorted(spec.required_tools)

        task.depends = [d for d in (task.depends or []) if d in id_set]
        if task.dependencies is not None:
            task.dependencies = list(task.depends)
        for dep in task.depends:
            if dep == task.id:
                raise PlanValidationError(f"任务 {task.id} 不能依赖自身")
        for tool in task.required_tools:
            if tool not in whitelist:
                raise PlanValidationError(f"工具不在白名单: {tool}")

    if _has_cycle(plan):
        raise PlanValidationError("任务依赖存在环")

    if not plan.execution_order:
        plan.execution_order = _topo_order(plan)
    else:
        plan.execution_order = [tid for tid in plan.execution_order if tid in id_set]
        missing = [tid for tid in ids if tid not in plan.execution_order]
        if missing:
            # 补齐未列入的 id，保持可执行
            plan.execution_order = _topo_order(plan)
    return plan


def _has_cycle(plan: ResearchPlan) -> bool:
    graph = {t.id: list(t.depends) for t in plan.tasks}
    visiting: set[str] = set()
    visited: set[str] = set()

    def dfs(node: str) -> bool:
        if node in visiting:
            return True
        if node in visited:
            return False
        visiting.add(node)
        for dep in graph.get(node, []):
            if dfs(dep):
                return True
        visiting.remove(node)
        visited.add(node)
        return False

    return any(dfs(node) for node in graph)


def _topo_order(plan: ResearchPlan) -> list[str]:
    deps = {t.id: set(t.depends) for t in plan.tasks}
    ready = sorted(tid for tid, d in deps.items() if not d)
    order: list[str] = []
    while ready:
        node = ready.pop(0)
        order.append(node)
        for tid, d in deps.items():
            if node in d:
                d.remove(node)
                if not d and tid not in order and tid not in ready:
                    ready.append(tid)
        ready.sort()
    if len(order) != len(plan.tasks):
        raise PlanValidationError("无法生成拓扑执行顺序")
    return order
