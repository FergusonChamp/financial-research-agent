"""实验确定性指标（基于 TraceRecord；不调用 LLM）。"""

from __future__ import annotations

import re
from typing import Any

from agent_base.evaluation.metrics import (
    extract_answer,
    extract_retrieval_chunks,
    mean_reciprocal_rank,
    recall_at_k,
    source_matches,
    total_latency_ms,
)
from agent_base.tracing.models import TraceRecord
from langgraph_rag.experiments.dataset_builder import ExperimentCase

_WORD_RE = re.compile(r"[A-Za-z0-9_]{3,}")
_PATH_RE = re.compile(
    r"(?:concepts|how_to|tutorials|faq|examples|reference)/[\w./-]+\.md",
    re.IGNORECASE,
)


def keywords_from_reference(reference_answer: str, *, limit: int = 12) -> list[str]:
    """从 reference_answer 抽取关键词（确定性）。"""
    words = _WORD_RE.findall(reference_answer or "")
    # 去重保序，过滤过短/常见停用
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
        "into",
        "when",
        "will",
        "have",
        "has",
        "been",
        "also",
        "more",
        "than",
        "such",
        "any",
        "all",
        "not",
        "but",
        "its",
        "via",
    }
    out: list[str] = []
    seen: set[str] = set()
    for w in words:
        low = w.lower()
        if low in stop or low in seen:
            continue
        seen.add(low)
        out.append(low)
        if len(out) >= limit:
            break
    return out


def precision_at_k(
    chunks: list[dict[str, Any]],
    expected_sources: list[str],
    *,
    k: int,
) -> float:
    """Precision@K：top-K 中命中 expected 的比例；空 expected → 1.0。"""
    if not expected_sources:
        return 1.0
    top = chunks[:k]
    if not top:
        return 0.0
    hits = 0
    for chunk in top:
        path = str(chunk.get("source_path") or "")
        if any(source_matches(path, exp) for exp in expected_sources):
            hits += 1
    return hits / float(len(top))


def hit_rate(
    chunks: list[dict[str, Any]],
    expected_sources: list[str],
    *,
    k: int,
) -> float:
    """Hit Rate：至少命中一个 expected；空 expected → 1.0。"""
    return recall_at_k(chunks, expected_sources, k=k)


def keyword_coverage_from_reference(
    answer: str,
    reference_answer: str,
    *,
    expected_keywords: list[str] | None = None,
) -> float:
    kws = list(expected_keywords or []) or keywords_from_reference(reference_answer)
    if not kws:
        return 1.0
    text = (answer or "").lower()
    hits = sum(1 for kw in kws if kw.lower() in text)
    return hits / len(kws)


def citation_accuracy(answer: str, chunks: list[dict[str, Any]]) -> float | None:
    """若 answer 含 source path，检查是否均来自 retrieved；无 citation → None。"""
    cited = _PATH_RE.findall(answer or "")
    if not cited:
        return None
    retrieved = [str(c.get("source_path") or "") for c in chunks]
    ok = 0
    for cite in cited:
        if any(source_matches(path, cite) for path in retrieved):
            ok += 1
    return ok / float(len(cited))


def compute_case_metrics(
    trace: TraceRecord,
    case: ExperimentCase,
    *,
    k: int,
) -> dict[str, Any]:
    """单案指标字典。"""
    chunks = extract_retrieval_chunks(trace)
    answer = extract_answer(trace)
    if not answer and trace.metadata.get("answer"):
        answer = str(trace.metadata["answer"])
    citation = citation_accuracy(answer, chunks)
    return {
        "recall_at_k": recall_at_k(chunks, case.expected_sources, k=k),
        "precision_at_k": precision_at_k(chunks, case.expected_sources, k=k),
        "mrr": mean_reciprocal_rank(chunks, case.expected_sources, k=k),
        "hit_rate": hit_rate(chunks, case.expected_sources, k=k),
        "keyword_coverage": keyword_coverage_from_reference(
            answer,
            case.reference_answer,
            expected_keywords=case.expected_keywords,
        ),
        "answer_length": float(len(answer or "")),
        "citation_accuracy": citation,
        "latency_ms": total_latency_ms(trace),
        "answer": answer,
    }


def aggregate_metrics(case_rows: list[dict[str, Any]]) -> dict[str, float]:
    """对数值指标求均值；并提供 report 短键别名。"""
    keys = (
        "recall_at_k",
        "precision_at_k",
        "mrr",
        "hit_rate",
        "keyword_coverage",
        "answer_length",
        "latency_ms",
    )
    agg: dict[str, float] = {}
    if not case_rows:
        return {k: 0.0 for k in keys}
    for key in keys:
        vals = [float(r["metrics"][key]) for r in case_rows if key in r["metrics"]]
        agg[key] = sum(vals) / len(vals) if vals else 0.0
    cites = [
        float(r["metrics"]["citation_accuracy"])
        for r in case_rows
        if r["metrics"].get("citation_accuracy") is not None
    ]
    if cites:
        agg["citation_accuracy"] = sum(cites) / len(cites)
    judge_scores: list[float] = []
    for r in case_rows:
        j = r.get("judge")
        if isinstance(j, dict) and "correctness" in j:
            grounded = j.get("groundedness", j.get("faithfulness", 0))
            judge_scores.append(
                (
                    float(j.get("correctness", 0))
                    + float(j.get("completeness", 0))
                    + float(grounded)
                )
                / 3.0
            )
    if judge_scores:
        agg["judge_mean"] = sum(judge_scores) / len(judge_scores)
        agg["judge_score"] = agg["judge_mean"]
    # report 短键
    agg["recall"] = agg.get("recall_at_k", 0.0)
    agg["precision"] = agg.get("precision_at_k", 0.0)
    agg["keyword"] = agg.get("keyword_coverage", 0.0)
    agg["latency"] = agg.get("latency_ms", 0.0)
    return agg
