"""确定性财务计算器：LLM 不负责计算。"""

from __future__ import annotations

from typing import Any
from uuid import uuid4

from agent_base.agent_core.context import RunContext
from agent_base.tools.base import BaseTool, ToolResult

from financial_agent.evidence.schemas import CalculationResult


def revenue_growth(current: float, previous: float) -> float:
    if previous == 0:
        raise ValueError("previous revenue 不能为 0")
    return (current - previous) / previous


def cagr(start_value: float, end_value: float, years: float) -> float:
    if start_value <= 0 or years <= 0:
        raise ValueError("CAGR 需要正的起始值与年数")
    return (end_value / start_value) ** (1.0 / years) - 1.0


def margin(numerator: float, denominator: float) -> float:
    if denominator == 0:
        raise ValueError("margin 分母不能为 0")
    return numerator / denominator


def pe_ratio(price: float, eps: float) -> float:
    if eps == 0:
        raise ValueError("EPS 不能为 0")
    return price / eps


def pb_ratio(price: float, book_value_per_share: float) -> float:
    if book_value_per_share == 0:
        raise ValueError("每股净资产不能为 0")
    return price / book_value_per_share


_METRIC_FUNCS = {
    "revenue_growth": ("(current - previous) / previous", revenue_growth),
    "cagr": ("(end / start) ** (1/years) - 1", cagr),
    "margin": ("numerator / denominator", margin),
    "pe": ("price / eps", pe_ratio),
    "pb": ("price / book_value_per_share", pb_ratio),
}


class FinancialCalculatorTool(BaseTool):
    name = "financial_calculator"
    description = "计算 revenue_growth / CAGR / margin / PE / PB"
    permission = "*"
    timeout = 10.0
    output_schema = {
        "type": "object",
        "properties": {
            "calculation": {"type": "object"},
        },
    }

    def schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "metric": {
                    "type": "string",
                    "enum": list(_METRIC_FUNCS.keys()),
                },
                "inputs": {"type": "object"},
                "period": {"type": "string"},
                "unit": {"type": "string"},
                "currency": {"type": "string"},
                "source_evidence_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                },
            },
            "required": ["metric", "inputs"],
        }

    async def ainvoke(self, args: dict[str, Any], ctx: RunContext) -> ToolResult:
        _ = ctx
        metric = str(args.get("metric") or "").strip().lower()
        inputs = dict(args.get("inputs") or {})
        if metric not in _METRIC_FUNCS:
            return ToolResult(success=False, error=f"不支持的指标: {metric}")
        formula, fn = _METRIC_FUNCS[metric]
        try:
            if metric == "revenue_growth":
                value = fn(float(inputs["current"]), float(inputs["previous"]))
                unit = "ratio"
            elif metric == "cagr":
                value = fn(
                    float(inputs["start_value"]),
                    float(inputs["end_value"]),
                    float(inputs["years"]),
                )
                unit = "ratio"
            elif metric == "margin":
                value = fn(float(inputs["numerator"]), float(inputs["denominator"]))
                unit = "ratio"
            elif metric == "pe":
                value = fn(float(inputs["price"]), float(inputs["eps"]))
                unit = "x"
            else:  # pb
                value = fn(float(inputs["price"]), float(inputs["book_value_per_share"]))
                unit = "x"
        except (KeyError, TypeError, ValueError) as exc:
            return ToolResult(success=False, error=f"计算失败: {exc}")

        calc = CalculationResult(
            id=f"calc_{uuid4().hex[:10]}",
            metric=metric,
            inputs=inputs,
            formula=formula,
            value=float(value),
            unit=str(args.get("unit") or unit),
            period=args.get("period"),
            currency=args.get("currency"),
            source_evidence_ids=list(args.get("source_evidence_ids") or []),
        )
        return ToolResult(
            success=True,
            output={"calculation": calc.model_dump()},
            metadata={"metric": metric, "value": calc.value},
        )
