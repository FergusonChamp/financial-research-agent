"""Token 用量采集与成本估算接口。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

from agent_base.llm.types import TokenUsage


@dataclass
class CostRecord:
    """单次调用的成本记录。"""

    model: str
    usage: TokenUsage
    cost: float
    currency: str = "USD"


class UsageCollector:
    """累计多次 LLM 调用的 Token 用量。"""

    def __init__(self) -> None:
        self._total = TokenUsage()
        self._by_model: dict[str, TokenUsage] = {}
        self._call_count = 0

    def add(self, model: str, usage: TokenUsage) -> None:
        self._total = self._total + usage
        prev = self._by_model.get(model, TokenUsage())
        self._by_model[model] = prev + usage
        self._call_count += 1

    @property
    def total(self) -> TokenUsage:
        return self._total

    @property
    def call_count(self) -> int:
        return self._call_count

    def by_model(self) -> dict[str, TokenUsage]:
        return dict(self._by_model)

    def reset(self) -> None:
        self._total = TokenUsage()
        self._by_model.clear()
        self._call_count = 0


@runtime_checkable
class CostEstimator(Protocol):
    """成本估算接口：按模型与用量计算费用。"""

    def estimate(self, model: str, usage: TokenUsage) -> CostRecord:
        ...


class NoOpCostEstimator:
    """默认不估算成本（返回 0）。"""

    def estimate(self, model: str, usage: TokenUsage) -> CostRecord:
        return CostRecord(model=model, usage=usage, cost=0.0)


@dataclass
class ModelPrice:
    """模型单价（每 1K tokens）。"""

    prompt_per_1k: float = 0.0
    completion_per_1k: float = 0.0
    currency: str = "USD"


class TableCostEstimator:
    """基于价目表的成本估算器。"""

    def __init__(self, prices: dict[str, ModelPrice] | None = None) -> None:
        self.prices: dict[str, ModelPrice] = prices or {}

    def estimate(self, model: str, usage: TokenUsage) -> CostRecord:
        price = self.prices.get(model, ModelPrice())
        cost = (
            usage.prompt_tokens / 1000.0 * price.prompt_per_1k
            + usage.completion_tokens / 1000.0 * price.completion_per_1k
        )
        return CostRecord(model=model, usage=usage, cost=cost, currency=price.currency)

    @classmethod
    def from_yaml(cls, path: str | Path) -> TableCostEstimator:
        """从 YAML 加载价目表。格式见 configs/models/prices.example.yaml。"""
        import yaml

        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        prices: dict[str, ModelPrice] = {}
        for model, cfg in (data.get("prices") or {}).items():
            prices[model] = ModelPrice(
                prompt_per_1k=float(cfg.get("prompt_per_1k", 0)),
                completion_per_1k=float(cfg.get("completion_per_1k", 0)),
                currency=str(cfg.get("currency", "USD")),
            )
        return cls(prices=prices)


@dataclass
class CostTracker:
    """累计成本跟踪（可选配合 UsageCollector 使用）。"""

    estimator: CostEstimator = field(default_factory=NoOpCostEstimator)
    records: list[CostRecord] = field(default_factory=list)

    def track(self, model: str, usage: TokenUsage) -> CostRecord:
        record = self.estimator.estimate(model, usage)
        self.records.append(record)
        return record

    @property
    def total_cost(self) -> float:
        return sum(r.cost for r in self.records)
