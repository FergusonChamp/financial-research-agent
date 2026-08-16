"""金融工具注册。"""

from agent_base.tools.registry import ToolRegistry

from financial_agent.tools.company_resolver import CompanyResolverTool
from financial_agent.tools.financial_calculator import FinancialCalculatorTool
from financial_agent.tools.financial_data import FinancialDataTool
from financial_agent.tools.retrieval_tool import FinancialRetrievalTool


def build_tool_registry(*, retriever: object | None = None) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(CompanyResolverTool())
    registry.register(FinancialDataTool())
    registry.register(FinancialCalculatorTool())
    registry.register(FinancialRetrievalTool(retriever=retriever))
    return registry


__all__ = [
    "CompanyResolverTool",
    "FinancialCalculatorTool",
    "FinancialDataTool",
    "FinancialRetrievalTool",
    "build_tool_registry",
]
