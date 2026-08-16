"""live 验收：若干 A 股公司 + 不存在公司。pytest -m live。"""

from __future__ import annotations

import pytest

from financial_agent.runner import run_research

LIVE_CASES = [
    ("分析贵州茅台未来投资价值", "贵州茅台", "600519"),
    ("分析招商银行未来投资价值", "招商银行", "600036"),
    ("分析宁德时代未来投资价值", "宁德时代", "300750"),
    ("分析比亚迪未来投资价值", "比亚迪", "002594"),
    ("分析中芯国际未来投资价值", "中芯国际", "688981"),
    ("分析恒瑞医药未来投资价值", "恒瑞医药", "600276"),
    ("分析美的集团未来投资价值", "美的集团", "000333"),
]


def _assert_no_sample(state: dict) -> None:
    for ev in state.get("evidence_ledger") or []:
        source = str(ev.get("source") or "")
        meta = dict(ev.get("metadata") or {})
        blob = source + str(meta.get("url") or "") + str(meta.get("provider") or "")
        assert "sample://" not in blob
        assert "sample_financial_adapter" not in blob
        assert "fixture" not in str(meta.get("provider") or "")


@pytest.mark.live
@pytest.mark.asyncio
@pytest.mark.parametrize("query,name,code", LIVE_CASES)
async def test_live_ashare_company(query: str, name: str, code: str, tmp_path):
    result = await run_research(
        query,
        save_trace=True,
        print_metrics=False,
        allow_sample_fallback=False,
        session_id=f"live-{code}",
        trace_dir=tmp_path,
    )
    state = result.state
    entity = state.get("entity") or {}
    assert entity.get("name") == name
    assert str(entity.get("ticker") or "").startswith(code)
    _assert_no_sample(state)
    evidence = state.get("evidence_ledger") or []
    assert evidence
    assert any((ev.get("metadata") or {}).get("url") for ev in evidence)
    assert result.status in {"completed", "degraded"}
    assert state.get("report")
    assert state.get("final_answer")


@pytest.mark.live
@pytest.mark.asyncio
async def test_live_nonexistent_company_fails(tmp_path):
    result = await run_research(
        "分析不存在的公司飞天神龙股份未来投资价值",
        save_trace=True,
        print_metrics=False,
        allow_sample_fallback=False,
        session_id="live-missing",
        trace_dir=tmp_path,
    )
    state = result.state
    assert result.status == "failed"
    assert state.get("entity_error")
    domain = state.get("node_domain_status") or {}
    assert domain.get("resolve_entity") == "failed"
    assert domain.get("planning") == "skipped"
    assert not state.get("evidence_ledger")
    report = state.get("report") or {}
    assert report.get("status") == "degraded"
    assert (state.get("verification") or {}).get("passed") is False
    assert state.get("gate_action") == "failed"
