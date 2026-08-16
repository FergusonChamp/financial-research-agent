"""Procedure 依赖图：拓扑序、task id 约定与 blocked 传播。"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any, Iterable

from financial_agent.evidence.schemas import TaskStatus
from financial_agent.research.procedure.schema import ResearchProcedure, ResearchStep

# 聚合用哨兵：成败混合时不向下游传播失败
_AGG_PARTIAL = "partial"


def step_task_id(step_id: str) -> str:
    """单 method（或未声明 method）时的兼容 task id。"""
    return f"proc_{step_id}"


def step_method_task_id(step_id: str, method: str) -> str:
    return f"proc_{step_id}__{method}"


def method_capability_pairs(step: ResearchStep) -> list[tuple[str, str]]:
    """methods × capabilities 按下标 zip；methods 空则退回单 capability。"""
    methods = [m for m in (step.research_methods or []) if m]
    caps = [c for c in (step.required_capabilities or []) if c]
    if not caps and step.capability_id:
        caps = [step.capability_id]
    if not methods:
        if step.capability_id:
            return [("", step.capability_id)]
        if caps:
            return [("", caps[0])]
        return []
    n = min(len(methods), len(caps)) if caps else len(methods)
    if not caps:
        # 仅有 methods：全部挂到主 capability
        primary = step.capability_id or ""
        return [(methods[i], primary) for i in range(len(methods))]
    return [(methods[i], caps[i]) for i in range(n)]


_TOPIC_KEYS = frozenset(
    {
        "competition",
        "industry_change",
        "policy",
        "risk",
        "business_quality",
        "industry",
    }
)


def task_ids_for_step(step: ResearchStep) -> list[str]:
    """定性多 topic → 每 topic 一 id；否则按 method 数展开。"""
    topics = [k for k in (step.input_requirements or []) if k in _TOPIC_KEYS]
    qualitative = str(step.capability_id or "") == "qualitative_topic_research"
    if qualitative and len(topics) > 1:
        return [step_method_task_id(step.id, t) for t in topics]
    pairs = method_capability_pairs(step)
    if len(pairs) <= 1:
        return [step_task_id(step.id)]
    return [step_method_task_id(step.id, m) for m, _ in pairs if m]


def method_for_task_id(step: ResearchStep, task_id: str) -> str | None:
    """从 task id 反查 method 名（单 task 时取唯一 method）。"""
    pairs = method_capability_pairs(step)
    if len(pairs) <= 1:
        if task_id == step_task_id(step.id) and pairs:
            return pairs[0][0] or None
        return None
    prefix = f"proc_{step.id}__"
    if task_id.startswith(prefix):
        return task_id[len(prefix) :] or None
    return None


def _gap_succeeded_for_method(
    step_id: str,
    method: str | None,
    task_status: dict[str, str],
) -> bool:
    """审计用：任一 gap_{step}__{method}_r* / gap_{step}_r* 成功即视为 method 完成。"""
    succeeded = TaskStatus.SUCCEEDED.value
    if method:
        prefix = f"gap_{step_id}__{method}_r"
        if any(
            tid.startswith(prefix) and st == succeeded
            for tid, st in task_status.items()
        ):
            return True
    # 单 method / 无 method 名的 gap
    bare_prefix = f"gap_{step_id}_r"
    return any(
        tid.startswith(bare_prefix)
        and "__" not in tid[len(f"gap_{step_id}") :]
        and st == succeeded
        for tid, st in task_status.items()
    )


def effective_method_task_status(
    step: ResearchStep,
    task_id: str,
    task_status: dict[str, str],
) -> str:
    """proc_* 状态；若 gap_* 已成功则提升为 succeeded（仅审计，不改写状态）。"""
    raw = str(task_status.get(task_id, TaskStatus.PENDING.value))
    if raw == TaskStatus.SUCCEEDED.value:
        return raw
    method = method_for_task_id(step, task_id)
    if _gap_succeeded_for_method(step.id, method, task_status):
        return TaskStatus.SUCCEEDED.value
    # 多 method 时 method 可能为空字符串（兼容单 task）
    if method is None and len(task_ids_for_step(step)) <= 1:
        pairs = method_capability_pairs(step)
        m = pairs[0][0] if pairs else None
        if _gap_succeeded_for_method(step.id, m or None, task_status):
            return TaskStatus.SUCCEEDED.value
    return raw


def aggregate_step_task_status(
    step: ResearchStep,
    task_status: dict[str, str],
    *,
    fold_gaps: bool = False,
) -> str:
    """聚合一步下全部 method task 状态。

    - 全 succeeded → succeeded
    - 全 blocked → blocked
    - 全 failed（或 failed+blocked）→ failed
    - 成败混合 → partial（不对下游 propagate）
    - 其余 → pending

    fold_gaps=True 时，将成功的 gap_* 计入 method 完成（供 coverage 审计）。
    """
    ids = task_ids_for_step(step)
    if not ids:
        return TaskStatus.PENDING.value
    if fold_gaps:
        statuses = [
            effective_method_task_status(step, tid, task_status) for tid in ids
        ]
    else:
        statuses = [
            str(task_status.get(tid, TaskStatus.PENDING.value)) for tid in ids
        ]
    if all(s == TaskStatus.SUCCEEDED.value for s in statuses):
        return TaskStatus.SUCCEEDED.value
    if all(s == TaskStatus.BLOCKED.value for s in statuses):
        return TaskStatus.BLOCKED.value
    terminal_bad = {
        TaskStatus.FAILED.value,
        TaskStatus.BLOCKED.value,
        TaskStatus.SKIPPED.value,
    }
    if all(s in terminal_bad for s in statuses):
        if any(s == TaskStatus.FAILED.value for s in statuses):
            return TaskStatus.FAILED.value
        if any(s == TaskStatus.SKIPPED.value for s in statuses):
            return TaskStatus.SKIPPED.value
        return TaskStatus.BLOCKED.value
    if any(s == TaskStatus.SUCCEEDED.value for s in statuses) and any(
        s in terminal_bad for s in statuses
    ):
        return _AGG_PARTIAL
    return TaskStatus.PENDING.value


def topological_order(steps: Iterable[ResearchStep]) -> list[str]:
    """Kahn 拓扑排序；环则回退声明顺序。"""
    items = list(steps)
    ids = [s.id for s in items]
    id_set = set(ids)
    indeg: dict[str, int] = {sid: 0 for sid in ids}
    graph: dict[str, list[str]] = defaultdict(list)
    for step in items:
        for dep in step.depends_on:
            if dep not in id_set:
                continue
            graph[dep].append(step.id)
            indeg[step.id] = indeg.get(step.id, 0) + 1
    queue = deque([sid for sid in ids if indeg.get(sid, 0) == 0])
    order: list[str] = []
    while queue:
        cur = queue.popleft()
        order.append(cur)
        for nxt in graph.get(cur, []):
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                queue.append(nxt)
    if len(order) != len(ids):
        return ids
    return order


def propagate_blocked(
    procedure: ResearchProcedure | dict[str, Any],
    task_status: dict[str, str],
) -> dict[str, str]:
    """前置 required step 聚合失败/阻塞 → 下游 required step 全部 method task 标 BLOCKED。

    单 method 失败导致的 partial 不向下游传播。
    不依赖失败步的步骤保持原状态（如 risk_analysis）。
    """
    proc = (
        procedure
        if isinstance(procedure, ResearchProcedure)
        else ResearchProcedure.model_validate(procedure or {})
    )
    status = dict(task_status or {})
    by_id = {s.id: s for s in proc.steps}
    blocking = {
        TaskStatus.FAILED.value,
        TaskStatus.BLOCKED.value,
        TaskStatus.SKIPPED.value,
    }
    changed = True
    while changed:
        changed = False
        for step in proc.steps:
            if not step.required:
                continue
            tids = task_ids_for_step(step)
            # 若该步全部已 terminal，跳过
            if tids and all(
                status.get(t) in {
                    TaskStatus.SUCCEEDED.value,
                    TaskStatus.BLOCKED.value,
                    TaskStatus.SKIPPED.value,
                    TaskStatus.FAILED.value,
                }
                for t in tids
            ):
                continue
            for dep in step.depends_on:
                dep_step = by_id.get(dep)
                if dep_step is None or not dep_step.required:
                    continue
                agg = aggregate_step_task_status(dep_step, status)
                if agg in blocking:
                    for tid in tids:
                        if status.get(tid) != TaskStatus.BLOCKED.value:
                            status[tid] = TaskStatus.BLOCKED.value
                            changed = True
                    break
    return status


def dependents_of(procedure: ResearchProcedure, step_id: str) -> list[str]:
    return [s.id for s in procedure.steps if step_id in (s.depends_on or [])]


__all__ = [
    "aggregate_step_task_status",
    "dependents_of",
    "effective_method_task_status",
    "method_capability_pairs",
    "method_for_task_id",
    "propagate_blocked",
    "step_method_task_id",
    "step_task_id",
    "task_ids_for_step",
    "topological_order",
]
