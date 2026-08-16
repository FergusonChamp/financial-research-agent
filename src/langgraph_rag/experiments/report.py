"""实验结果对比与 Markdown 报告。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langgraph_rag.experiments.ranking import (
    next_optimization_decision,
    pick_winner,
    rank_experiments,
    write_ranking_md,
)


def load_experiment_results(results_dir: Path | str) -> list[dict[str, Any]]:
    root = Path(results_dir)
    rows: list[dict[str, Any]] = []
    for path in sorted(root.glob("experiment_*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        data["_path"] = str(path)
        rows.append(data)
    return rows


def compare_table(results: list[dict[str, Any]]) -> str:
    """Primary metrics 对比表。"""
    header = (
        "| config | Recall | MRR | Keyword | Citation | Latency |\n"
        "| --- | --- | --- | --- | --- | --- |"
    )
    lines = [header]
    for row in results:
        agg = row.get("aggregates") or row.get("metrics") or {}
        label = row.get("label") or row.get("experiment_id") or "?"
        recall = agg.get("recall", agg.get("recall_at_k"))
        mrr = agg.get("mrr")
        keyword = agg.get("keyword", agg.get("keyword_coverage"))
        citation = agg.get("citation_accuracy")
        latency = agg.get("latency", agg.get("latency_ms"))
        lines.append(
            "| {label} | {recall} | {mrr} | {keyword} | {citation} | {latency} |".format(
                label=label,
                recall=_fmt(recall),
                mrr=_fmt(mrr),
                keyword=_fmt(keyword),
                citation=_fmt(citation) if citation is not None else "n/a",
                latency=_fmt_latency(latency),
            )
        )
    return "\n".join(lines)


def build_report_markdown(results: list[dict[str, Any]]) -> str:
    """Primary / Secondary / Judge + Recommendations + next decision。"""
    if not results:
        return "# RAG Benchmark Report\n\nNo results.\n"

    ranked = rank_experiments(results)
    best_score = ranked[0]
    best_latency = min(
        results,
        key=lambda r: float(
            (r.get("aggregates") or {}).get(
                "latency", (r.get("aggregates") or {}).get("latency_ms") or 0
            )
        ),
    )
    winner_cfg = best_score.get("config") or {}

    parts = [
        "# RAG Benchmark Report",
        "",
        "## Primary Metrics",
        "",
        "Recall@K · MRR · Keyword Coverage · Citation Accuracy",
        "",
        compare_table(results),
        "",
        "## Secondary Metrics",
        "",
        "| config | Latency | Answer length |",
        "| --- | --- | --- |",
    ]
    for row in results:
        agg = row.get("aggregates") or {}
        label = row.get("label") or row.get("experiment_id")
        parts.append(
            f"| {label} | {_fmt_latency(agg.get('latency', agg.get('latency_ms')))} | "
            f"{_fmt(agg.get('answer_length'))} |"
        )

    parts.extend(
        [
            "",
            "## Optional LLM Judge",
            "",
            "Judge scores (correctness / completeness / groundedness) are **not** "
            "used in primary ranking. Enable with `RAG_ENABLE_LLM_JUDGE=true`.",
            "",
            "## Recommendations",
            "",
            f"- **Best by composite score:** `{best_score.get('label')}` "
            f"(score={float(best_score.get('score') or 0):.3f})",
            f"- **Best Latency:** `{best_latency.get('label')}`",
            "",
            "### Best configuration",
            "",
            f"- chunk: `{winner_cfg.get('chunk_strategy')}`",
            f"- top_k: `{winner_cfg.get('top_k')}`",
            f"- expand: `{winner_cfg.get('expand_parent_context')}`",
            f"- max_context_length: `{winner_cfg.get('max_context_length')}`",
            f"- Recall: `{_fmt(_agg_get(best_score, 'recall', 'recall_at_k'))}`",
            f"- MRR: `{_fmt(_agg_get(best_score, 'mrr'))}`",
            f"- Latency: `{_fmt_latency(_agg_get(best_score, 'latency', 'latency_ms'))}`",
            "",
            next_optimization_decision(results),
        ]
    )
    return "\n".join(parts)


def _agg_get(row: dict[str, Any], *keys: str) -> Any:
    agg = row.get("aggregates") or {}
    for key in keys:
        if key in agg:
            return agg[key]
    return None


def write_report(results_dir: Path | str, report_name: str = "report.md") -> Path:
    root = Path(results_dir)
    results = load_experiment_results(root)
    text = build_report_markdown(results)
    out = root / report_name
    out.write_text(text, encoding="utf-8")
    write_ranking_md(results, root)
    return out


def write_latest_summary(
    results: list[dict[str, Any]],
    results_dir: Path | str,
) -> Path:
    """写入 latest.json：configs + 聚合 metrics 列表。"""
    root = Path(results_dir)
    root.mkdir(parents=True, exist_ok=True)
    ranked = rank_experiments(results)
    winner = pick_winner(results)
    payload = {
        "experiments": [
            {
                "experiment_id": r.get("experiment_id"),
                "label": r.get("label"),
                "config": r.get("config"),
                "metrics": {
                    "recall": (r.get("aggregates") or {}).get(
                        "recall", (r.get("aggregates") or {}).get("recall_at_k")
                    ),
                    "precision": (r.get("aggregates") or {}).get(
                        "precision", (r.get("aggregates") or {}).get("precision_at_k")
                    ),
                    "mrr": (r.get("aggregates") or {}).get("mrr"),
                    "keyword": (r.get("aggregates") or {}).get(
                        "keyword", (r.get("aggregates") or {}).get("keyword_coverage")
                    ),
                    "citation_accuracy": (r.get("aggregates") or {}).get(
                        "citation_accuracy"
                    ),
                    "judge_score": (r.get("aggregates") or {}).get(
                        "judge_score", (r.get("aggregates") or {}).get("judge_mean")
                    ),
                    "latency": (r.get("aggregates") or {}).get(
                        "latency", (r.get("aggregates") or {}).get("latency_ms")
                    ),
                    "score": next(
                        (
                            x.get("score")
                            for x in ranked
                            if x.get("experiment_id") == r.get("experiment_id")
                        ),
                        None,
                    ),
                },
            }
            for r in results
        ],
        "best": {
            "experiment_id": (winner or {}).get("experiment_id"),
            "label": (winner or {}).get("label"),
            "config": (winner or {}).get("config"),
            "score": (winner or {}).get("score"),
        }
        if winner
        else None,
    }
    out = root / "latest.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return str(value)


def _fmt_latency(value: Any) -> str:
    if value is None:
        return "n/a"
    try:
        ms = float(value)
        if ms >= 1000:
            return f"{ms / 1000.0:.1f}s"
        return f"{ms:.0f}ms"
    except (TypeError, ValueError):
        return str(value)
