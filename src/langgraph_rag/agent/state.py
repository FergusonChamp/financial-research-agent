"""RAG Agent 图状态：扩展 AgentState，供业务 DAG 节点共享。"""

from __future__ import annotations

from typing import Any

from agent_base.graph.state import AgentState


class RAGAgentState(AgentState, total=False):
    """RAG DAG 节点间数据协议。

    不存 embedding / Qdrant / LLM 客户端等运行时依赖。
    """

    need_rag: bool
    route_reason: str | None
    rewritten_queries: list[str]
    retrieved_chunks: list[Any]
    answer: str | None
    verified: bool | None
    verification_result: str | None
