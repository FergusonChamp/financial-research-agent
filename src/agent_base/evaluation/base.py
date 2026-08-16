"""评测用例 / 数据集 / 评估器 / 报告。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass
class EvaluationCase:
    """评测用例（主名称）。"""

    id: str
    input: dict[str, Any]
    expected: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)


# 兼容旧名
EvalCase = EvaluationCase


@dataclass
class EvalResult:
    case_id: str
    score: float
    passed: bool
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class Dataset:
    """评测数据集。"""

    id: str
    name: str
    cases: list[EvaluationCase] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvaluationReport:
    """数据集批量评测报告。"""

    dataset_id: str
    results: list[EvalResult] = field(default_factory=list)
    passed_count: int = 0
    failed_count: int = 0
    pass_rate: float = 0.0
    summary: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_results(cls, dataset_id: str, results: list[EvalResult]) -> EvaluationReport:
        passed = sum(1 for r in results if r.passed)
        failed = len(results) - passed
        rate = (passed / len(results)) if results else 0.0
        return cls(
            dataset_id=dataset_id,
            results=results,
            passed_count=passed,
            failed_count=failed,
            pass_rate=rate,
            summary={"total": len(results), "passed": passed, "failed": failed},
        )


@runtime_checkable
class Evaluator(Protocol):
    async def evaluate(self, case: EvaluationCase, actual: Any) -> EvalResult:
        ...


class NoOpEvaluator:
    async def evaluate(self, case: EvaluationCase, actual: Any) -> EvalResult:
        return EvalResult(case_id=case.id, score=0.0, passed=False, details={"reason": "noop"})


class EvalRunner:
    """批量运行用例：先通过可调用生产者产出结果，再打分。"""

    def __init__(self, evaluator: Evaluator) -> None:
        self.evaluator = evaluator

    async def run(
        self,
        cases: list[EvaluationCase],
        producer,
    ) -> list[EvalResult]:
        results: list[EvalResult] = []
        for case in cases:
            actual = await producer(case)
            results.append(await self.evaluator.evaluate(case, actual))
        return results

    async def run_dataset(self, dataset: Dataset, producer) -> EvaluationReport:
        results = await self.run(dataset.cases, producer)
        return EvaluationReport.from_results(dataset.id, results)


# 兼容别名
Runner = EvalRunner
