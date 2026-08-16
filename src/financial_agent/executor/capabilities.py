"""任务类型与执行器之间的能力契约。"""

from __future__ import annotations

from dataclasses import dataclass, field

from financial_agent.evidence.schemas import TaskType

FINANCIAL_METRICS = frozenset(
    {
        "revenue_growth",
        "earnings_growth",
        "cagr",
        "margin",
        "net_margin",
        "gross_margin",
    }
)
VALUATION_METRICS = frozenset({"pe", "pb"})
BANK_METRICS = frozenset(
    {"npl_ratio", "capital_adequacy", "nim", "provision_coverage"}
)
SUPPORTED_METRICS = FINANCIAL_METRICS | VALUATION_METRICS | BANK_METRICS

METRIC_ALIASES: dict[str, str] = {
    "revenue_cagr": "cagr",
    "sales_growth": "revenue_growth",
    "yoy_growth": "revenue_growth",
    "earnings_growth": "earnings_growth",
    "profit_growth": "earnings_growth",
    "net_profit_growth": "earnings_growth",
    "net_profit_margin": "net_margin",
    "profit_margin": "net_margin",
    "net_margin": "net_margin",
    "gross_profit_margin": "gross_margin",
    "gross_margin": "gross_margin",
    "margin": "margin",
    "roe": "roe",
    "roa": "roa",
    "debt_ratio": "debt_ratio",
    "ocf": "ocf",
    "fcf": "fcf",
    "operating_cash_flow": "ocf",
    "free_cash_flow": "fcf",
    "pe_ratio": "pe",
    "pb_ratio": "pb",
    "price_to_earnings": "pe",
    "price_to_book": "pb",
    "npl": "npl_ratio",
    "npl_ratio": "npl_ratio",
    "不良贷款率": "npl_ratio",
    "capital_adequacy": "capital_adequacy",
    "car": "capital_adequacy",
    "资本充足率": "capital_adequacy",
    "nim": "nim",
    "净息差": "nim",
    "provision_coverage": "provision_coverage",
    "拨备覆盖率": "provision_coverage",
}

EXECUTABLE_METRICS = frozenset(
    {
        "revenue_growth",
        "earnings_growth",
        "cagr",
        "margin",
        "net_margin",
        "gross_margin",
        "pe",
        "pb",
        "roe",
        "roa",
        "debt_ratio",
        "ocf",
        "fcf",
    }
)
DECLARED_UNIMPLEMENTED_METRICS = BANK_METRICS
DEFAULT_FINANCIAL_METRICS = ["revenue_growth", "cagr", "margin"]
DEFAULT_VALUATION_METRICS = ["pe", "pb"]


@dataclass(frozen=True)
class CapabilitySpec:
    task_type: TaskType
    executor: str
    allowed_metrics: frozenset[str] = field(default_factory=frozenset)
    required_tools: frozenset[str] = field(default_factory=frozenset)
    description: str = ""


CAPABILITIES: dict[TaskType, CapabilitySpec] = {
    TaskType.RETRIEVAL: CapabilitySpec(
        task_type=TaskType.RETRIEVAL,
        executor="research",
        required_tools=frozenset({"financial_retrieval"}),
        description="财务资料检索",
    ),
    TaskType.RESEARCH: CapabilitySpec(
        task_type=TaskType.RESEARCH,
        executor="research",
        required_tools=frozenset({"financial_retrieval"}),
        description="主题研究检索",
    ),
    TaskType.CALCULATION: CapabilitySpec(
        task_type=TaskType.CALCULATION,
        executor="financial",
        allowed_metrics=(EXECUTABLE_METRICS | BANK_METRICS) - VALUATION_METRICS,
        required_tools=frozenset({"financial_calculator"}),
        description="财务指标计算",
    ),
    TaskType.FINANCIAL_ANALYSIS: CapabilitySpec(
        task_type=TaskType.FINANCIAL_ANALYSIS,
        executor="financial",
        allowed_metrics=(EXECUTABLE_METRICS | BANK_METRICS) - VALUATION_METRICS,
        required_tools=frozenset({"financial_calculator"}),
        description="财务分析与指标计算",
    ),
    TaskType.VALUATION: CapabilitySpec(
        task_type=TaskType.VALUATION,
        executor="valuation",
        allowed_metrics=VALUATION_METRICS,
        required_tools=frozenset({"financial_calculator"}),
        description="PE/PB 估值",
    ),
    TaskType.ANALYSIS: CapabilitySpec(
        task_type=TaskType.ANALYSIS,
        executor="analysis",
        description="定性综合分析（基于已有 Evidence/Claim）",
    ),
}


class CapabilityError(ValueError):
    """能力契约校验失败。"""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def normalize_metric(raw: str) -> str | None:
    """将指标别名规范化为受控 capability id。"""
    key = (raw or "").strip().lower().replace(" ", "_").replace("-", "_")
    if not key:
        return None
    if key in EXECUTABLE_METRICS or key in SUPPORTED_METRICS:
        return key
    return METRIC_ALIASES.get(key)


def normalize_metrics(
    metrics: list[str] | None,
    *,
    task_type: TaskType | str,
    fallback: list[str] | None = None,
) -> tuple[list[str], list[str]]:
    """返回规范化后的支持指标和原始不支持指标。"""
    tt = TaskType(task_type)
    spec = CAPABILITIES.get(tt)
    allowed = set(spec.allowed_metrics) if spec else set(EXECUTABLE_METRICS)
    unsupported: list[str] = []
    out: list[str] = []
    seen: set[str] = set()

    for raw in metrics or []:
        norm = normalize_metric(str(raw))
        if norm is None or (allowed and norm not in allowed):
            # calc 任务上的 raw revenue → 派生增速，避免 unsupported 噪音
            if (
                tt in {TaskType.CALCULATION, TaskType.FINANCIAL_ANALYSIS}
                and str(raw).strip().lower() in {"revenue", "net_profit"}
            ):
                norm = (
                    "revenue_growth"
                    if str(raw).strip().lower() == "revenue"
                    else "earnings_growth"
                )
                if allowed and norm not in allowed:
                    unsupported.append(str(raw))
                    continue
            else:
                unsupported.append(str(raw))
                continue
        if norm not in seen:
            seen.add(norm)
            out.append(norm)

    if not out:
        selected = list(fallback or [])
        if not selected:
            if tt == TaskType.VALUATION:
                selected = list(DEFAULT_VALUATION_METRICS)
            elif tt in {TaskType.CALCULATION, TaskType.FINANCIAL_ANALYSIS}:
                selected = list(DEFAULT_FINANCIAL_METRICS)
        out = selected
    return out, unsupported


def executor_for_task_type(task_type: TaskType | str) -> str:
    tt = TaskType(task_type)
    spec = CAPABILITIES.get(tt)
    if spec is None:
        raise CapabilityError("unknown_task_type", f"未知任务类型: {task_type}")
    return spec.executor


def supported_metrics_for(task_type: TaskType | str) -> frozenset[str]:
    spec = CAPABILITIES.get(TaskType(task_type))
    return spec.allowed_metrics if spec else frozenset()
