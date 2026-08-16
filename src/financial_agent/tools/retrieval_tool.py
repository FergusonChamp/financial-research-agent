"""检索工具：封装 FinancialRetriever（运行期真实 A 股数据）。"""

from __future__ import annotations

from typing import Any

from agent_base.agent_core.context import RunContext
from agent_base.tools.base import BaseTool, ToolResult

from financial_agent.retrieval.financial_retriever import FinancialRetriever


class FinancialRetrievalTool(BaseTool):
    name = "financial_retrieval"
    description = "按公司文档类型/期间检索年报与财务证据，返回 Evidence"
    permission = "*"
    timeout = 90.0

    def __init__(self, retriever: FinancialRetriever | None = None) -> None:
        self.retriever = retriever or FinancialRetriever()

    def schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "top_k": {"type": "integer", "default": 5},
                "filters": {"type": "object"},
            },
            "required": ["query"],
        }

    async def ainvoke(self, args: dict[str, Any], ctx: RunContext) -> ToolResult:
        _ = ctx
        query = str(args.get("query") or "")
        top_k = int(args.get("top_k") or 5)
        filters = dict(args.get("filters") or {})
        evidence = await self.retriever.search(query, top_k=top_k, filters=filters)
        return ToolResult(
            success=True,
            output={"evidence": [e.model_dump() for e in evidence]},
            metadata={
                "count": len(evidence),
                "filters": filters,
                "backend": getattr(self.retriever, "backend_kind", None),
            },
        )
