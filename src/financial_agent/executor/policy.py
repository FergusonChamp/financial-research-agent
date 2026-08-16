"""有界执行策略。"""

from __future__ import annotations

DEFAULT_MAX_TASKS = 8
DEFAULT_MAX_PLAN_RETRIES = 2
DEFAULT_MAX_TASK_RETRIES = 1
DEFAULT_TOOL_WHITELIST = frozenset(
    {
        "company_resolver",
        "financial_data",
        "financial_calculator",
        "financial_retrieval",
    }
)
