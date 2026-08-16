"""live：宁德时代必须走真实 LLM + A 股数据（非 demo）。"""

from __future__ import annotations

import pytest

from financial_agent.runner import run_research
from research_api.services.debug_projector import project_debug


@pytest.mark.live
@pytest.mark.asyncio
async def test_ningde_real_llm_pipeline(tmp_path):
    query = "分析宁德时代(300750)未来投资价值"
    result = await run_research(
        query,
        save_trace=True,
        print_metrics=False,
        allow_sample_fallback=False,
        require_llm=True,
        session_id="live-ningde-llm",
        trace_dir=tmp_path,
    )
    state = result.state
    entity = state.get("entity") or {}
    assert str(entity.get("ticker") or "").startswith("300750")
    assert entity.get("name") == "宁德时代"

    dbg = project_debug(
        research_id="live-ningde",
        state=state,
        trace_record=result.trace_record,
        llm_calls=result.llm_calls,
    )
    assert dbg["demo_path"] is False
    assert dbg["evidence_count"] > 0
    assert dbg["calculations_count"] > 0
    assert dbg["llm_calls"], "必须存在真实 LLM call"
    nodes = {c.get("node") for c in dbg["llm_calls"]}
    assert nodes & {"resolve_intent_entity", "generate_report"}, nodes

    for ev in state.get("evidence_ledger") or []:
        blob = str(ev.get("source") or "") + str((ev.get("metadata") or {}).get("url") or "")
        assert "sample://" not in blob
    for calc in state.get("calculations") or []:
        assert calc.get("source_evidence_ids"), calc

    report = state.get("report") or {}
    assert report
    # 非茅台 hardcoded 样例
    text = (report.get("executive_summary") or "") + (report.get("title") or "")
    assert "贵州茅台" not in text
    assert float(report.get("confidence") or 0) > 0
    assert (state.get("metadata") or {}).get("report_generator") in {
        "llm",
        "template_fallback",
    }
    # 有证据时不应走纯 demo 秒答：至少一条 LLM latency
    assert any(
        (c.get("latency_ms") or 0) > 50 for c in dbg["llm_calls"]
    ), dbg["llm_calls"]
