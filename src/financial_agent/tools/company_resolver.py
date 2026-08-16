"""公司实体解析工具（真实 A 股 Provider）。"""

from __future__ import annotations

import re
from typing import Any

from agent_base.agent_core.context import RunContext
from agent_base.tools.base import BaseTool, ToolResult

from financial_agent.providers.ashare.entity_provider import AshareEntityProvider
from financial_agent.providers.ashare.errors import (
    EntityNotFoundError,
    ProviderUnavailableError,
)


class CompanyResolverTool(BaseTool):
    name = "company_resolver"
    description = "从查询中解析 A 股公司名称与 ticker"
    permission = "*"
    timeout = 30.0

    def __init__(self, entity_provider: AshareEntityProvider | None = None) -> None:
        self.entity_provider = entity_provider or AshareEntityProvider()

    def schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
            },
            "required": ["query"],
        }

    def _resolve_period(self, query: str) -> dict[str, Any]:
        m = re.search(r"(20\d{2})\s*[-—~至到]\s*(20\d{2})", query)
        if m:
            return {
                "start": m.group(1),
                "end": m.group(2),
                "label": f"{m.group(1)}-{m.group(2)}",
            }
        if "三年" in query or "最近三年" in query:
            return {"start": "2022", "end": "2024", "label": "2022-2024"}
        years = re.findall(r"(20\d{2})", query)
        if len(years) >= 2:
            return {"start": years[0], "end": years[1], "label": f"{years[0]}-{years[1]}"}
        if len(years) == 1:
            y = years[0]
            return {"start": str(int(y) - 3), "end": y, "label": f"{int(y)-3}-{y}"}
        return {"start": "2021", "end": "2024", "label": "2021-2024"}

    def _entity_dict(self, entity: Any) -> dict[str, Any]:
        return {
            "name": entity.name,
            "ticker": entity.ticker,
            "industry": entity.industry,
            "aliases": list(entity.aliases or []),
            "exchange": entity.exchange,
            "symbol": entity.symbol,
        }

    async def ainvoke(self, args: dict[str, Any], ctx: RunContext) -> ToolResult:
        _ = ctx
        query = str(args.get("query") or "")
        try:
            try:
                entities = self.entity_provider.resolve_all(query)
            except EntityNotFoundError:
                entities = [self.entity_provider.resolve(query)]
            entity = entities[0]
        except EntityNotFoundError as exc:
            return ToolResult(
                success=False,
                error=str(exc),
                output={"code": exc.code},
                metadata={"code": exc.code},
            )
        except ProviderUnavailableError as exc:
            return ToolResult(
                success=False,
                error=str(exc),
                output={"code": exc.code},
                metadata={"code": exc.code},
            )
        period = self._resolve_period(query)
        entity_dicts = [self._entity_dict(e) for e in entities]
        return ToolResult(
            success=True,
            output={
                "entity": entity_dicts[0],
                "entities": entity_dicts,
                "period": period,
            },
        )
