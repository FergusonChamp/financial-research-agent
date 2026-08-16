"""debug_projector 合同。"""

from __future__ import annotations

from research_api.services.debug_projector import project_debug


def test_project_debug_counts_and_demo_false():
    state = {
        "trace_id": "t1",
        "run_status": "completed",
        "entity": {"ticker": "300750"},
        "evidence_ledger": [
            {
                "id": "e1",
                "source": "akshare://x",
                "document": "财务摘要",
                "metadata": {
                    "provider": "akshare",
                    "url": "https://example.com/a",
                    "ticker": "300750",
                },
            }
        ],
        "calculations": [{"id": "c1", "source_evidence_ids": ["e1"]}],
        "metadata": {
            "llm_calls": [
                {
                    "model": "qwen-plus",
                    "node": "generate_report",
                    "latency_ms": 1200,
                    "token_usage": {"total_tokens": 100},
                }
            ],
            "report_generator": "llm",
            "demo_path": False,
        },
    }
    dbg = project_debug(research_id="r1", state=state)
    assert dbg["evidence_count"] == 1
    assert dbg["calculations_count"] == 1
    assert dbg["demo_path"] is False
    assert dbg["llm_calls"][0]["node"] == "generate_report"
    assert dbg["data_sources"][0]["provider"] == "akshare"


def test_project_debug_detects_sample_demo_path():
    state = {
        "evidence_ledger": [
            {
                "id": "mt_ar_2024_rev",
                "source": "sample" + "://moutai",
                "metadata": {},
            }
        ],
        "calculations": [],
        "metadata": {},
    }
    dbg = project_debug(research_id="r", state=state)
    assert dbg["demo_path"] is True
