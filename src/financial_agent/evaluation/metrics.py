"""金融研究评测指标：区分链接完整性与研究正确性代理。"""

from __future__ import annotations

from typing import Any


def citation_completeness(
    claims: list[dict[str, Any]],
    evidence_ids: set[str],
) -> float:
    """Claim 引用的 evidence_id 全部存在的比例（链接完整性，非语义准确率）。"""
    if not claims:
        return 0.0
    ok = 0
    for claim in claims:
        ids = list(claim.get("evidence_ids") or [])
        if ids and all(i in evidence_ids for i in ids):
            ok += 1
    return ok / len(claims)


def evidence_coverage(claims: list[dict[str, Any]]) -> float:
    """拥有至少一条 evidence 或 calculation 的 Claim 比例。"""
    if not claims:
        return 0.0
    ok = 0
    for claim in claims:
        if claim.get("evidence_ids") or claim.get("calculation_ids"):
            ok += 1
    return ok / len(claims)


def calculation_link_accuracy(
    claims: list[dict[str, Any]],
    calculations: list[dict[str, Any]],
) -> float:
    """数字 Claim 是否关联有效 Calculation ID（链接完整性，非数值验算）。"""
    calc_ids = {c.get("id") for c in calculations if c.get("id")}
    numeric = [c for c in claims if c.get("claim_type") == "numeric"]
    if not numeric:
        return 1.0
    ok = 0
    for claim in numeric:
        ids = list(claim.get("calculation_ids") or [])
        if ids and all(i in calc_ids for i in ids):
            ok += 1
    return ok / len(numeric)


def calculation_value_accuracy(
    claims: list[dict[str, Any]],
    calculations: list[dict[str, Any]],
) -> float:
    """研究正确性代理：数字 Claim 文本是否包含对应 Calculation 值。"""
    import re

    calc_by_id = {c.get("id"): c for c in calculations if c.get("id")}
    numeric = [c for c in claims if c.get("claim_type") == "numeric"]
    if not numeric:
        return 1.0
    num_re = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)")
    ok = 0
    for claim in numeric:
        ids = list(claim.get("calculation_ids") or [])
        text = str(claim.get("text") or "")
        matched = False
        for cid in ids:
            calc = calc_by_id.get(cid)
            if not calc:
                continue
            try:
                value = float(calc.get("value"))
            except (TypeError, ValueError):
                continue
            candidates = {round(value, 4), round(value * 100.0, 2)}
            for m in num_re.finditer(text):
                try:
                    num = float(m.group(1))
                except ValueError:
                    continue
                if any(abs(num - cand) <= max(0.05, abs(cand) * 0.01) for cand in candidates):
                    matched = True
                    break
            if matched:
                break
        if matched:
            ok += 1
    return ok / len(numeric)


def task_completion(task_status: dict[str, str]) -> float:
    if not task_status:
        return 0.0
    succeeded = sum(1 for s in task_status.values() if s == "succeeded")
    return succeeded / len(task_status)


def research_correctness_proxy(state: dict[str, Any]) -> float:
    """综合正确性代理：数值一致 + 验证通过 + 非空计算（非金标准人工标注）。"""
    claims = list(state.get("claims") or [])
    calculations = list(state.get("calculations") or [])
    verification = state.get("verification") or {}
    value_acc = calculation_value_accuracy(claims, calculations)
    link_acc = calculation_link_accuracy(claims, calculations)
    verified = 1.0 if verification.get("passed") else (
        0.5 if verification else 0.0
    )
    has_calc = 1.0 if calculations else 0.0
    return round(0.4 * value_acc + 0.2 * link_acc + 0.2 * verified + 0.2 * has_calc, 4)


def field_coverage(state: dict[str, Any]) -> float:
    completeness = (state.get("metadata") or {}).get("evidence_completeness") or {}
    coverage = completeness.get("coverage") or {}
    if "ratio" in coverage:
        try:
            return float(coverage["ratio"])
        except (TypeError, ValueError):
            return 0.0
    return 1.0 if coverage.get("complete") else 0.0


def peer_matrix_completeness(state: dict[str, Any]) -> float:
    matrices = list(state.get("peer_matrices") or [])
    if not matrices:
        intent = state.get("intent") or {}
        focus = set(intent.get("focus_areas") or [])
        if {"peer_comparison", "competition"} & focus:
            return 0.0
        return 1.0
    scores: list[float] = []
    for matrix in matrices:
        rows = list(matrix.get("rows") or [])
        tickers = set(matrix.get("tickers") or [])
        metrics = set(matrix.get("metrics") or [])
        if not rows or len(tickers) < 2 or not metrics:
            scores.append(0.0)
            continue
        expected = len(tickers) * len(metrics)
        filled = sum(1 for row in rows if row.get("value") is not None)
        scores.append(filled / expected if expected else 0.0)
    return round(sum(scores) / len(scores), 4)


def numeric_mismatch_rate(state: dict[str, Any]) -> float:
    issues = list((state.get("verification") or {}).get("issues") or [])
    if not issues:
        return 0.0
    mismatches = sum(1 for i in issues if i.get("code") == "numeric_mismatch")
    return round(mismatches / len(issues), 4)


def scrub_rate(state: dict[str, Any]) -> float:
    report = state.get("report") or {}
    reasons = list(report.get("degradation_reasons") or [])
    text = " ".join(
        [
            str(report.get("executive_summary") or ""),
            *[
                str(sec.get("content") or "")
                for sec in (report.get("sections") or [])
                if isinstance(sec, dict)
            ],
        ]
    )
    scrubbed = text.count("[未绑定数字已删除]")
    if scrubbed == 0:
        return 1.0 if "ungrounded_numbers_scrubbed" in reasons else 0.0
    # 以每百字符被删次数近似；封顶 1.0
    return round(min(1.0, scrubbed / max(1.0, len(text) / 100.0)), 4)


def replan_gain(state: dict[str, Any]) -> float:
    meta = state.get("metadata") or {}
    prev = meta.get("previous_missing_fields") or []
    curr = (meta.get("evidence_completeness") or {}).get("missing_fields") or meta.get(
        "missing_fields"
    ) or []
    if not prev:
        return 0.0 if curr else 1.0
    prev_n = len(prev)
    curr_n = len(curr)
    if prev_n <= 0:
        return 1.0
    return round(max(0.0, (prev_n - curr_n) / prev_n), 4)


def answerability_precision(state: dict[str, Any]) -> float:
    """粗代理：answered=true 且 coverage complete 记 1，否则按 coverage ratio。"""
    meta = state.get("metadata") or {}
    answered = meta.get("answerability_source") is not None and (
        state.get("gate_action") in {"pass", None}
        and state.get("run_status") == "completed"
    )
    coverage = field_coverage(state)
    if answered:
        return round(0.5 + 0.5 * coverage, 4)
    return round(coverage, 4)


def evaluate_research_state(state: dict[str, Any]) -> dict[str, float]:
    claims = list(state.get("claims") or [])
    evidence = list(state.get("evidence_ledger") or [])
    calculations = list(state.get("calculations") or [])
    evidence_ids = {e.get("id") for e in evidence if e.get("id")}
    return {
        "citation_completeness": citation_completeness(claims, evidence_ids),
        "evidence_coverage": evidence_coverage(claims),
        "calculation_link_accuracy": calculation_link_accuracy(claims, calculations),
        "calculation_value_accuracy": calculation_value_accuracy(claims, calculations),
        "research_correctness_proxy": research_correctness_proxy(state),
        "task_completion": task_completion(dict(state.get("task_status") or {})),
        "field_coverage": field_coverage(state),
        "peer_matrix_completeness": peer_matrix_completeness(state),
        "numeric_mismatch_rate": numeric_mismatch_rate(state),
        "scrub_rate": scrub_rate(state),
        "replan_gain": replan_gain(state),
        "answerability_precision": answerability_precision(state),
    }
