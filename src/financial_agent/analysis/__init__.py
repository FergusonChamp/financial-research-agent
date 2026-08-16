"""专业 Executor（非独立 Agent）。"""

from __future__ import annotations

from typing import Any

__all__ = [
    "AnalysisExecutor",
    "FinancialExecutor",
    "ResearchExecutor",
    "ValuationExecutor",
    "extract_metrics_from_evidence",
]


def __getattr__(name: str) -> Any:
    if name == "AnalysisExecutor":
        from financial_agent.analysis.analysis_executor import AnalysisExecutor

        return AnalysisExecutor
    if name == "FinancialExecutor":
        from financial_agent.analysis.financial_executor import FinancialExecutor

        return FinancialExecutor
    if name == "ResearchExecutor":
        from financial_agent.analysis.research_executor import ResearchExecutor

        return ResearchExecutor
    if name == "ValuationExecutor":
        from financial_agent.analysis.valuation_executor import ValuationExecutor

        return ValuationExecutor
    if name == "extract_metrics_from_evidence":
        from financial_agent.analysis.financial_extractor import (
            extract_metrics_from_evidence,
        )

        return extract_metrics_from_evidence
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
