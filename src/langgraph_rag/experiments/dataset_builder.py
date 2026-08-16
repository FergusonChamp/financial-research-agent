"""Experiment dataset：从 KB 审计与加载评测题。"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

Difficulty = Literal["easy", "medium", "hard", "negative"]
Category = Literal[
    "concept",
    "relationship",
    "lookup",
    "multi_doc",
    "negative",
]
CaseType = Literal[
    "factual",
    "conceptual",
    "relationship",
    "multi_hop",
    "negative",
]

_DEFAULT_KB = Path(__file__).resolve().parents[3] / "data" / "knowledge_base" / "langgraph"

_TYPE_TO_CATEGORY: dict[str, Category] = {
    "factual": "lookup",
    "conceptual": "concept",
    "relationship": "relationship",
    "multi_hop": "multi_doc",
    "negative": "negative",
}
_CATEGORY_TO_TYPE: dict[str, CaseType] = {
    "concept": "conceptual",
    "lookup": "factual",
    "relationship": "relationship",
    "multi_doc": "multi_hop",
    "negative": "negative",
}


class ExperimentCase(BaseModel):
    """单条实验 / Benchmark 评测用例。"""

    id: str
    question: str
    reference_answer: str
    expected_sources: list[str] = Field(default_factory=list)
    expected_keywords: list[str] = Field(default_factory=list)
    type: CaseType | None = None
    category: Category | None = None
    difficulty: Difficulty | None = None

    @field_validator("question", "reference_answer")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        if not str(v).strip():
            raise ValueError("不能为空")
        return str(v).strip()

    @model_validator(mode="after")
    def _sync_type_category(self) -> ExperimentCase:
        case_type = self.type
        category = self.category
        if case_type is None and category is not None:
            case_type = _CATEGORY_TO_TYPE.get(category, "factual")
            object.__setattr__(self, "type", case_type)
        if category is None and case_type is not None:
            category = _TYPE_TO_CATEGORY.get(case_type, "concept")
            object.__setattr__(self, "category", category)
        if case_type is None and category is None:
            object.__setattr__(self, "type", "factual")
            object.__setattr__(self, "category", "lookup")
        if self.difficulty is None:
            if self.type == "negative":
                object.__setattr__(self, "difficulty", "negative")
            elif self.type == "multi_hop":
                object.__setattr__(self, "difficulty", "hard")
            else:
                object.__setattr__(self, "difficulty", "medium")
        if not self.expected_keywords and self.reference_answer:
            words = re.findall(r"[A-Za-z0-9_]{3,}", self.reference_answer)
            stop = {
                "the",
                "and",
                "for",
                "with",
                "that",
                "this",
                "from",
                "your",
                "are",
                "you",
                "can",
                "use",
                "using",
            }
            kws: list[str] = []
            seen: set[str] = set()
            for w in words:
                low = w.lower()
                if low in stop or low in seen:
                    continue
                seen.add(low)
                kws.append(low)
                if len(kws) >= 8:
                    break
            object.__setattr__(self, "expected_keywords", kws)
        return self


class ExperimentDataset(BaseModel):
    """实验评测集。"""

    dataset_name: str = "langgraph_rag_eval"
    cases: list[ExperimentCase]

    def stats(self) -> dict[str, Any]:
        by_diff: dict[str, int] = {}
        by_cat: dict[str, int] = {}
        by_type: dict[str, int] = {}
        for c in self.cases:
            d = c.difficulty or "unknown"
            cat = c.category or "unknown"
            t = c.type or "unknown"
            by_diff[d] = by_diff.get(d, 0) + 1
            by_cat[cat] = by_cat.get(cat, 0) + 1
            by_type[t] = by_type.get(t, 0) + 1
        n = len(self.cases) or 1
        return {
            "total": len(self.cases),
            "by_difficulty": by_diff,
            "by_category": by_cat,
            "by_type": by_type,
            "difficulty_ratios": {k: v / n for k, v in by_diff.items()},
        }


def load_experiment_dataset(path: Path | str) -> ExperimentDataset:
    """从 JSON 加载实验数据集。"""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return ExperimentDataset(cases=raw)
    return ExperimentDataset.model_validate(raw)


def save_experiment_dataset(dataset: ExperimentDataset, path: Path | str) -> Path:
    """落盘数据集。"""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(dataset.model_dump(mode="json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return out


def audit_knowledge_base(kb_root: Path | str | None = None) -> dict[str, Any]:
    """审计 KB：文档数、目录结构、主题线索（只读）。"""
    root = Path(kb_root) if kb_root else _DEFAULT_KB
    if not root.is_dir():
        raise FileNotFoundError(f"KB 不存在: {root}")

    md_files = sorted(root.rglob("*.md"))
    ipynb_files = sorted(root.rglob("*.ipynb"))
    by_dir: dict[str, int] = {}
    for p in md_files + ipynb_files:
        rel = p.relative_to(root).as_posix()
        top = rel.split("/", 1)[0]
        by_dir[top] = by_dir.get(top, 0) + 1

    themes = sorted(
        {
            p.stem.replace("-", " ").replace("_", " ")
            for p in md_files
            if p.parent.name in {"concepts", "how_to", "tutorials", "faq"}
        }
    )
    return {
        "kb_root": str(root),
        "markdown_count": len(md_files),
        "notebook_count": len(ipynb_files),
        "total_content_files": len(md_files) + len(ipynb_files),
        "by_top_dir": by_dir,
        "sample_themes": themes[:40],
    }


def extract_evidence_snippet(
    kb_root: Path | str,
    relative_source: str,
    *,
    max_chars: int = 400,
) -> str:
    """从 KB 文件抽取正文片段作为 reference_answer 证据。"""
    path = Path(kb_root) / relative_source
    if not path.is_file():
        raise FileNotFoundError(f"证据源不存在: {path}")
    text = path.read_text(encoding="utf-8")
    if text.startswith("---"):
        parts = text.split("---", 2)
        text = parts[2] if len(parts) > 2 else text
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\{/\*.*?\*/\}", " ", text, flags=re.DOTALL)
    text = re.sub(r"[ \t]+", " ", text)
    lines = [
        ln.strip()
        for ln in text.splitlines()
        if ln.strip()
        and not ln.strip().startswith("#")
        and not ln.strip().startswith(">")
        and not ln.strip().startswith("|")
    ]
    joined = " ".join(lines)
    joined = re.sub(r"\s+", " ", joined).strip()
    if len(joined) > max_chars:
        joined = joined[: max_chars - 1].rstrip() + "…"
    return joined


def validate_dataset_balance(
    dataset: ExperimentDataset,
    *,
    min_cases: int = 50,
) -> list[str]:
    """返回校验警告列表（空表示通过硬性门槛）。"""
    warnings: list[str] = []
    n = len(dataset.cases)
    if n < min_cases:
        warnings.append(f"用例数 {n} < {min_cases}")
    types = {c.type for c in dataset.cases}
    for required in ("factual", "conceptual", "relationship", "multi_hop", "negative"):
        if required not in types:
            # 兼容旧 category 映射后的 type
            warnings.append(f"缺少 type={required}")
    return warnings
