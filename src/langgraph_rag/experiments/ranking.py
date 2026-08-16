"""Benchmark composite ranking（工程选型，不替代 primary metrics）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def _agg(row: dict[str, Any]) -> dict[str, Any]:
    return row.get("aggregates") or row.get("metrics") or {}


def metric_float(row: dict[str, Any], *keys: str, default: float = 0.0) -> float:
    agg = _agg(row)
    for key in keys:
        if key in agg and agg[key] is not None:
            try:
                return float(agg[key])
            except (TypeError, ValueError):
                continue
    return default


def composite_score(
    row: dict[str, Any],
    *,
    max_latency_ms: float,
) -> float:
    """score = 0.35*recall + 0.25*mrr + 0.20*citation + 0.10*keyword - 0.10*latency_norm。"""
    recall = metric_float(row, "recall", "recall_at_k")
    mrr = metric_float(row, "mrr")
    citation = metric_float(row, "citation_accuracy", default=0.0)
    keyword = metric_float(row, "keyword", "keyword_coverage")
    latency = metric_float(row, "latency", "latency_ms")
    latency_norm = (latency / max_latency_ms) if max_latency_ms > 0 else 0.0
    return (
        0.35 * recall
        + 0.25 * mrr
        + 0.20 * citation
        + 0.10 * keyword
        - 0.10 * latency_norm
    )


def rank_experiments(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """为每条结果附加 score，按 score 降序。"""
    if not results:
        return []
    max_lat = max(
        metric_float(r, "latency", "latency_ms") for r in results
    )
    ranked: list[dict[str, Any]] = []
    for row in results:
        item = dict(row)
        item["score"] = composite_score(row, max_latency_ms=max_lat)
        item["_score_parts"] = {
            "recall": metric_float(row, "recall", "recall_at_k"),
            "mrr": metric_float(row, "mrr"),
            "citation": metric_float(row, "citation_accuracy", default=0.0),
            "keyword": metric_float(row, "keyword", "keyword_coverage"),
            "latency_ms": metric_float(row, "latency", "latency_ms"),
            "latency_norm": (
                metric_float(row, "latency", "latency_ms") / max_lat
                if max_lat > 0
                else 0.0
            ),
        }
        ranked.append(item)
    ranked.sort(key=lambda r: float(r["score"]), reverse=True)
    return ranked


def pick_winner(results: list[dict[str, Any]]) -> dict[str, Any] | None:
    ranked = rank_experiments(results)
    return ranked[0] if ranked else None


def format_ranking_md(results: list[dict[str, Any]]) -> str:
    ranked = rank_experiments(results)
    lines = [
        "# Benchmark Ranking",
        "",
        "Score = `0.35*recall + 0.25*mrr + 0.20*citation + 0.10*keyword "
        "- 0.10*latency_norm`",
        "",
        "LLM Judge is **not** included in ranking.",
        "",
        "| Rank | Configuration | Score | Recall | MRR | Citation | Keyword | Latency |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for i, row in enumerate(ranked, start=1):
        parts = row.get("_score_parts") or {}
        label = row.get("label") or row.get("experiment_id") or "?"
        lines.append(
            "| {rank} | {label} | {score:.3f} | {recall:.2f} | {mrr:.2f} | "
            "{citation:.2f} | {keyword:.2f} | {latency:.0f}ms |".format(
                rank=i,
                label=label,
                score=float(row.get("score") or 0),
                recall=float(parts.get("recall") or 0),
                mrr=float(parts.get("mrr") or 0),
                citation=float(parts.get("citation") or 0),
                keyword=float(parts.get("keyword") or 0),
                latency=float(parts.get("latency_ms") or 0),
            )
        )
    lines.append("")
    if ranked:
        best = ranked[0]
        cfg = best.get("config") or {}
        lines.extend(
            [
                "## Best configuration",
                "",
                f"- chunk: `{cfg.get('chunk_strategy')}`",
                f"- top_k: `{cfg.get('top_k')}`",
                f"- expand_parent_context: `{cfg.get('expand_parent_context')}`",
                f"- max_context_length: `{cfg.get('max_context_length')}`",
                f"- score: **{float(best.get('score') or 0):.3f}**",
                "",
            ]
        )
    return "\n".join(lines)


def write_ranking_md(
    results: list[dict[str, Any]],
    results_dir: Path | str,
    *,
    name: str = "ranking.md",
) -> Path:
    root = Path(results_dir)
    root.mkdir(parents=True, exist_ok=True)
    out = root / name
    out.write_text(format_ranking_md(results), encoding="utf-8")
    return out


def next_optimization_decision(results: list[dict[str, Any]]) -> str:
    """根据最佳结果给出下一步建议。"""
    ranked = rank_experiments(results)
    if not ranked:
        return "No results; re-run benchmark."
    best = ranked[0]
    parts = best.get("_score_parts") or {}
    recall = float(parts.get("recall") or 0)
    keyword = float(parts.get("keyword") or 0)
    latency = float(parts.get("latency_ms") or 0)
    lines = ["## Next optimization decision", ""]
    if recall < 0.6:
        lines.append(
            "- **Recall 偏低** → 优先 chunk / query 优化（切块边界、threshold、索引重建）。"
        )
    elif keyword < 0.6 and recall >= 0.6:
        lines.append(
            "- **Recall 尚可但答案覆盖偏低** → 优先 prompt / context expand / 后续 rerank。"
        )
    else:
        lines.append("- **检索与关键词覆盖尚可** → 可微调 top_k / context 或开启 Judge 抽查。")
    if latency >= 8000:
        lines.append("- **Latency 偏高** → 降低 max_context_length / top_k / 关闭 expand。")
    lines.append("")
    return "\n".join(lines)
