"""静态检查：生产路径不得残留 sample/mock 公司逻辑。"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"

FORBIDDEN = (
    "_SAMPLE_DATA",
    "DEFAULT_FINANCIAL_DOCS",
    "sample://",
    "sample_financial_adapter",
)


def test_production_code_has_no_sample_markers() -> None:
    offenders: list[str] = []
    for path in SRC.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for token in FORBIDDEN:
            if token in text:
                offenders.append(f"{path.relative_to(ROOT)}:{token}")
    assert not offenders, "生产代码残留 sample 标记:\n" + "\n".join(offenders)


def test_research_service_does_not_construct_agent_or_fake_router() -> None:
    path = SRC / "research_api" / "services" / "research_service.py"
    text = path.read_text(encoding="utf-8")
    assert "FinancialResearchAgent" not in text
    assert "FakeModelRouter" not in text
    assert "from financial_agent.runner import" in text
    assert "run_research" in text
