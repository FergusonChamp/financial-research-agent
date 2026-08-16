"""评测集审计：校验 expected_sources 与 KB 对齐。"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from langgraph_rag.experiments.dataset_builder import (
    ExperimentCase,
    ExperimentDataset,
    load_experiment_dataset,
)

_DEFAULT_KB = (
    Path(__file__).resolve().parents[3] / "data" / "knowledge_base" / "langgraph"
)


def resolve_source_path(kb_root: Path, source: str) -> Path | None:
    """在 KB 下解析 expected_source 相对路径。"""
    rel = source.replace("\\", "/").lstrip("/")
    candidates = [
        kb_root / rel,
        kb_root / Path(rel).name,
    ]
    # 允许 basename 匹配
    for c in candidates:
        if c.is_file():
            return c
    for p in kb_root.rglob(Path(rel).name):
        if p.is_file() and rel.lower() in p.as_posix().replace("\\", "/").lower():
            return p
    return None


def audit_case(
    case: ExperimentCase,
    *,
    kb_root: Path,
) -> dict[str, Any]:
    """审计单案；返回 question_id / valid / matched_sources / issues。"""
    issues: list[str] = []
    matched: list[str] = []
    case_type = (case.type or "").lower()
    category = (case.category or "").lower()

    if not (case.reference_answer or "").strip():
        issues.append("empty_reference_answer")

    sources = list(case.expected_sources or [])

    # negative
    if case_type == "negative" or category == "negative":
        if sources:
            issues.append("negative_has_expected_sources")
    elif case_type in {"factual", "conceptual", "relationship"} or category in {
        "concept",
        "lookup",
        "relationship",
    }:
        if not sources:
            issues.append("non_negative_missing_expected_sources")

    # multi-hop
    if case_type in {"multi_hop", "multi-hop"} or category in {"multi_doc", "multi_hop"}:
        if len(sources) < 2:
            issues.append("multi_hop_needs_at_least_two_sources")

    for src in sources:
        path = resolve_source_path(kb_root, src)
        if path is None:
            issues.append(f"missing_source:{src}")
        else:
            try:
                matched.append(path.relative_to(kb_root).as_posix())
            except ValueError:
                matched.append(path.as_posix())

    return {
        "question_id": case.id,
        "valid": len(issues) == 0,
        "matched_sources": matched,
        "issues": issues,
        "type": case.type,
        "category": case.category,
        "expected_sources": sources,
    }


def audit_dataset(
    dataset: ExperimentDataset,
    *,
    kb_root: Path | str | None = None,
) -> dict[str, Any]:
    """审计整集。"""
    root = Path(kb_root) if kb_root else _DEFAULT_KB
    rows = [audit_case(c, kb_root=root) for c in dataset.cases]
    invalid = [r for r in rows if not r["valid"]]
    by_type: Counter[str] = Counter()
    by_category: Counter[str] = Counter()
    source_hits: Counter[str] = Counter()
    for c in dataset.cases:
        by_type[str(c.type or "unknown")] += 1
        by_category[str(c.category or "unknown")] += 1
        for s in c.expected_sources or []:
            source_hits[s] += 1
    return {
        "kb_root": str(root),
        "dataset_name": dataset.dataset_name,
        "total": len(rows),
        "valid_count": len(rows) - len(invalid),
        "invalid_count": len(invalid),
        "by_type": dict(by_type),
        "by_category": dict(by_category),
        "source_coverage": dict(source_hits.most_common()),
        "cases": rows,
    }


def write_dataset_audit_json(audit: dict[str, Any], path: Path | str) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def format_dataset_report_md(audit: dict[str, Any]) -> str:
    """生成 dataset_report.md。"""
    lines = [
        "# Dataset Audit Report",
        "",
        f"- dataset: `{audit.get('dataset_name')}`",
        f"- kb: `{audit.get('kb_root')}`",
        f"- total: **{audit.get('total')}**",
        f"- valid: **{audit.get('valid_count')}**",
        f"- invalid: **{audit.get('invalid_count')}**",
        "",
        "## Category / Type counts",
        "",
        "| category | count |",
        "| --- | --- |",
    ]
    for k, v in sorted((audit.get("by_category") or {}).items()):
        lines.append(f"| {k} | {v} |")
    lines.extend(
        [
            "",
            "| type | count |",
            "| --- | --- |",
        ]
    )
    for k, v in sorted((audit.get("by_type") or {}).items()):
        lines.append(f"| {k} | {v} |")

    lines.extend(["", "## Source coverage", "", "| source | questions |", "| --- | --- |"])
    coverage = audit.get("source_coverage") or {}
    for src, n in list(coverage.items())[:40]:
        lines.append(f"| `{src}` | {n} |")
    if len(coverage) > 40:
        lines.append(f"| … | ({len(coverage) - 40} more) |")

    invalid = [c for c in (audit.get("cases") or []) if not c.get("valid")]
    lines.extend(["", "## Invalid questions", ""])
    if not invalid:
        lines.append("None.")
    else:
        for row in invalid:
            lines.append(
                f"- `{row.get('question_id')}`: {', '.join(row.get('issues') or [])}"
            )
    lines.append("")
    return "\n".join(lines)


def write_dataset_report_md(audit: dict[str, Any], path: Path | str) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(format_dataset_report_md(audit), encoding="utf-8")
    return out


def run_audit_to_dir(
    dataset_path: Path | str,
    out_dir: Path | str,
    *,
    kb_root: Path | str | None = None,
) -> dict[str, Any]:
    dataset = load_experiment_dataset(dataset_path)
    audit = audit_dataset(dataset, kb_root=kb_root)
    root = Path(out_dir)
    write_dataset_audit_json(audit, root / "dataset_audit.json")
    write_dataset_report_md(audit, root / "dataset_report.md")
    return audit
