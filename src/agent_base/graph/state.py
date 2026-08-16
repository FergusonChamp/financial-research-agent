"""Agent 图状态：扩展 BaseAgentState，供 LangGraph StateGraph 使用。

不绑定具体 Agent 实现；不 import LangGraph。
"""

from __future__ import annotations

from typing import Any

from agent_base.workflow.state import BaseAgentState


class AgentState(BaseAgentState, total=False):
    """图节点间共享的数据协议（在 BaseAgentState 之上扩展）。

    - messages / error / metadata：继承自 BaseAgentState
    - query：用户查询
    - context_items：运行时多为 ContextItem 实例列表
    - output：最终生成文本
    """

    query: str
    context_items: list[Any]
    output: str | None
