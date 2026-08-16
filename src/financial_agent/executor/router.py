"""按任务类型路由到 Specialized Executor。"""

from __future__ import annotations

from financial_agent.evidence.schemas import TaskType
from financial_agent.executor.capabilities import executor_for_task_type


def route_task_type(task_type: TaskType | str) -> str:
    """返回 research | financial | valuation | analysis。"""
    return executor_for_task_type(task_type)
