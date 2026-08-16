"""占位评分器。"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from agent_base.evaluation.base import EvalResult, EvaluationCase


@runtime_checkable
class Scorer(Protocol):
    async def score(self, case: EvaluationCase, actual: Any) -> EvalResult:
        ...


class ExactMatchScorer:
    """简单精确匹配评估器，用于冒烟测试。"""

    async def evaluate(self, case: EvaluationCase, actual: Any) -> EvalResult:
        passed = actual == case.expected
        return EvalResult(
            case_id=case.id,
            score=1.0 if passed else 0.0,
            passed=passed,
            details={"expected": case.expected, "actual": actual},
        )

    async def score(self, case: EvaluationCase, actual: Any) -> EvalResult:
        return await self.evaluate(case, actual)
