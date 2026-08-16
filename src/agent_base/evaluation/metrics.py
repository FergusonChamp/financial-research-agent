"""确定性评测指标（基于 TraceRecord，不调用 LLM）。"""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import Any

from agent_base.evaluation.dataset import EvaluationCase
from agent_base.tracing.models import TraceRecord


def _source_path_of(chunk: Any) -> str:
    if isinstance(chunk, dict):
        return str(chunk.get("source_path") or "")
    return str(getattr(chunk, "source_path", "") or "")


def extract_retrieval_chunks(trace: TraceRecord) -> list[dict[str, Any]]:
    """从 retrieval span 取出精简 chunk 列表。"""
    for span in trace.spans:
        if span.name != "retrieval":
            continue
        out = span.output
        if isinstance(out, dict):
            chunks = out.get("retrieved_chunks") or []
            if isinstance(chunks, list):
                normalized: list[dict[str, Any]] = []
                for c in chunks:
                    if isinstance(c, dict):
                        normalized.append(c)
                    else:
                        normalized.append({"source_path": _source_path_of(c)})
                return normalized
    return []


def extract_answer(trace: TraceRecord) -> str:
    """从 generation span 取出 answer。"""
    for span in trace.spans:
        if span.name != "generation":
            continue
        out = span.output
        if isinstance(out, dict) and out.get("answer") is not None:
            return str(out["answer"])
    return ""


def total_latency_ms(trace: TraceRecord) -> float:
    """各 span duration_ms 之和。"""
    total = 0.0
    for span in trace.spans:
        if span.duration_ms is not None:
            total += float(span.duration_ms)
    return total


def source_matches(source_path: str, expected: str) -> bool:
    """expected 为 source_path 后缀/子串，或与 basename 相等（忽略大小写）。"""
    sp = (source_path or "").replace("\\", "/").lower()
    exp = (expected or "").replace("\\", "/").lower().strip()
    if not exp:
        return False
    if exp in sp:
        return True
    base = PurePosixPath(sp).name
    return base == exp or base == PurePosixPath(exp).name


def _first_hit_rank(
    chunks: list[dict[str, Any]],
    expected_sources: list[str],
    *,
    k: int,
) -> int | None:
    """返回 1-based rank；未命中返回 None。"""
    for i, chunk in enumerate(chunks[:k], start=1):
        path = _source_path_of(chunk)
        for exp in expected_sources:
            if source_matches(path, exp):
                return i
    return None


def recall_at_k(
    chunks: list[dict[str, Any]],
    expected_sources: list[str],
    *,
    k: int = 5,
) -> float:
    """Recall@K：top-K 任意命中 expected → 1，否则 0。空 expected → 1.0。"""
    if not expected_sources:
        return 1.0
    return 1.0 if _first_hit_rank(chunks, expected_sources, k=k) is not None else 0.0


def mean_reciprocal_rank(
    chunks: list[dict[str, Any]],
    expected_sources: list[str],
    *,
    k: int = 5,
) -> float:
    """MRR：1/rank；未命中 0。空 expected → 1.0。"""
    if not expected_sources:
        return 1.0
    rank = _first_hit_rank(chunks, expected_sources, k=k)
    if rank is None:
        return 0.0
    return 1.0 / float(rank)


def keyword_coverage(answer: str, expected_keywords: list[str]) -> float:
    """命中关键词数 / 总数；空 keywords → 1.0。"""
    if not expected_keywords:
        return 1.0
    text = (answer or "").lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in text)
    return hits / len(expected_keywords)


def answer_length(answer: str) -> float:
    return float(len(answer or ""))


def evaluate_trace(
    trace: TraceRecord,
    case: EvaluationCase,
    *,
    k: int = 5,
) -> dict[str, float]:
    """对单条 Trace + Case 计算指标字典。"""
    chunks = extract_retrieval_chunks(trace)
    answer = extract_answer(trace)
    return {
        "recall_at_k": recall_at_k(chunks, case.expected_sources, k=k),
        "mrr": mean_reciprocal_rank(chunks, case.expected_sources, k=k),
        "keyword_coverage": keyword_coverage(answer, case.expected_keywords),
        "answer_length": answer_length(answer),
        "latency_ms": total_latency_ms(trace),
    }
