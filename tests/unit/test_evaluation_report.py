"""评测数据集与报告测试。"""

from __future__ import annotations

import pytest

from agent_base.evaluation import (
    Dataset,
    EvalCase,
    EvalRunner,
    EvaluationCase,
    ExactMatchScorer,
)


@pytest.mark.asyncio
async def test_run_dataset_report() -> None:
    assert EvalCase is EvaluationCase
    dataset = Dataset(
        id="ds1",
        name="冒烟",
        cases=[
            EvaluationCase(id="1", input={}, expected="a"),
            EvaluationCase(id="2", input={}, expected="b"),
        ],
    )

    async def producer(case: EvaluationCase):
        return "a" if case.id == "1" else "wrong"

    report = await EvalRunner(ExactMatchScorer()).run_dataset(dataset, producer)
    assert report.dataset_id == "ds1"
    assert report.passed_count == 1
    assert report.failed_count == 1
    assert report.pass_rate == 0.5
