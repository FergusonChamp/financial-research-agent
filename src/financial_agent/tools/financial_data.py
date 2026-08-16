"""金融数据工具：真实 A 股财务/行情 Provider。"""

from __future__ import annotations

from typing import Any

from agent_base.agent_core.context import RunContext
from agent_base.tools.base import BaseTool, ToolResult

from financial_agent.providers.ashare.errors import ProviderUnavailableError
from financial_agent.providers.ashare.financial_provider import AshareFinancialProvider


class FinancialDataTool(BaseTool):
    name = "financial_data"
    description = "获取 A 股结构化财务与估值输入（AkShare）"
    permission = "*"
    timeout = 45.0

    def __init__(self, provider: AshareFinancialProvider | None = None) -> None:
        self.provider = provider or AshareFinancialProvider()

    def schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "company": {"type": "string"},
                "ticker": {"type": "string"},
                "fields": {
                    "type": "array",
                    "items": {"type": "string"},
                },
            },
            "required": ["company"],
        }

    async def ainvoke(self, args: dict[str, Any], ctx: RunContext) -> ToolResult:
        _ = ctx
        company = str(args.get("company") or "").strip()
        ticker = str(args.get("ticker") or "").strip()
        if not ticker:
            return ToolResult(
                success=False,
                error=f"缺少 ticker，无法获取财务数据: {company}",
                metadata={"code": "missing_ticker"},
            )
        try:
            evidence = self.provider.build_evidence_pack(ticker=ticker, company=company)
        except ProviderUnavailableError as exc:
            return ToolResult(success=False, error=str(exc), metadata={"code": exc.code})

        annuals = []
        market = None
        for ev in evidence:
            meta = ev.metadata or {}
            if meta.get("document_type") == "annual_report":
                annuals.append(
                    {
                        "period": ev.period,
                        "revenue": meta.get("revenue"),
                        "net_profit": meta.get("net_profit"),
                        "eps": meta.get("eps"),
                        "book_value_per_share": meta.get("book_value_per_share"),
                        "source_url": meta.get("url"),
                        "evidence_id": ev.id,
                    }
                )
            elif meta.get("document_type") == "announcement" and meta.get("price") is not None:
                market = {
                    "as_of_date": ev.date,
                    "price": meta.get("price"),
                    "eps": meta.get("eps"),
                    "book_value_per_share": meta.get("book_value_per_share"),
                    "peer_pe": meta.get("peer_pe"),
                    "peer_pb": meta.get("peer_pb"),
                    "source_url": meta.get("url"),
                    "evidence_id": ev.id,
                }
        if not annuals:
            return ToolResult(
                success=False, error=f"未获取到年度财务数据: {company}/{ticker}"
            )
        return ToolResult(
            success=True,
            output={
                "company": company,
                "ticker": ticker,
                "currency": "CNY",
                "annuals": annuals,
                "market": market,
                "evidence": [e.model_dump() for e in evidence],
                "source": "akshare",
                "as_of_date": (market or {}).get("as_of_date"),
            },
            metadata={"provider": "akshare", "company": company, "ticker": ticker},
        )
