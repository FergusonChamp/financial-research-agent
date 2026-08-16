"""基于 Trace 的评测数据集（与 ExactMatch 冒烟 EvaluationCase 并存）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class EvaluationCase(BaseModel):
    """单条 RAG/Agent 评测用例（question + 期望来源/关键词）。"""

    id: str
    question: str
    expected_sources: list[str] = Field(default_factory=list)
    expected_keywords: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvaluationDataset(BaseModel):
    """评测数据集。"""

    id: str = "default"
    name: str = "dataset"
    cases: list[EvaluationCase] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


def load_dataset(path: str | Path) -> EvaluationDataset:
    """从 JSON 加载数据集；支持 `{cases:[...]}` 或纯数组。"""
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        cases = [EvaluationCase.model_validate(item) for item in raw]
        return EvaluationDataset(
            id=p.stem,
            name=p.stem,
            cases=cases,
        )
    if isinstance(raw, dict):
        cases_raw = raw.get("cases", [])
        cases = [EvaluationCase.model_validate(item) for item in cases_raw]
        return EvaluationDataset(
            id=str(raw.get("id") or p.stem),
            name=str(raw.get("name") or p.stem),
            cases=cases,
            metadata=dict(raw.get("metadata") or {}),
        )
    raise ValueError(f"不支持的 dataset JSON 结构: {type(raw)!r}")
