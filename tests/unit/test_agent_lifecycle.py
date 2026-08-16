"""BaseAgent 生命周期单元测试。"""

from __future__ import annotations

from typing import Any

import pytest

from agent_base.agent_core.base import BaseAgent
from agent_base.agent_core.config import AgentConfig
from agent_base.agent_core.context import RunContext
from agent_base.agent_core.metadata import AgentMetadata
from agent_base.observability.tracing import NoOpTracer
from agent_base.workflow.runner import WorkflowRunner


class _Graph:
    async def ainvoke(
        self,
        state: dict[str, Any],
        config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {**state, "ok": True}


class SampleAgent(BaseAgent):
    def build_graph(self) -> Any:
        return _Graph()


@pytest.mark.asyncio
async def test_lifecycle_setup_run_shutdown() -> None:
    agent = SampleAgent(
        metadata=AgentMetadata(id="sample", name="Sample"),
        config=AgentConfig(),
        workflow_runner=WorkflowRunner(tracer=NoOpTracer()),
        tracer=NoOpTracer(),
    )
    with pytest.raises(RuntimeError, match="尚未初始化"):
        _ = agent.graph

    await agent.setup()
    assert agent.graph is not None

    result = await agent.run(RunContext(), {"messages": []})
    assert result.success is True
    assert result.state.get("ok") is True
    assert result.trace_id is not None

    await agent.shutdown()
    with pytest.raises(RuntimeError, match="尚未初始化"):
        _ = agent.graph


@pytest.mark.asyncio
async def test_run_auto_setup() -> None:
    agent = SampleAgent(
        metadata=AgentMetadata(id="sample2", name="Sample2"),
        workflow_runner=WorkflowRunner(),
    )
    result = await agent.run(RunContext(), {"messages": [{"role": "user", "content": "x"}]})
    assert result.success is True


@pytest.mark.asyncio
async def test_run_failure_normalized() -> None:
    class BadGraph:
        async def ainvoke(self, state, config=None):
            raise RuntimeError("boom")

    class BadAgent(BaseAgent):
        def build_graph(self) -> Any:
            return BadGraph()

    agent = BadAgent(
        metadata=AgentMetadata(id="bad", name="Bad"),
        workflow_runner=WorkflowRunner(),
        tracer=NoOpTracer(),
    )
    result = await agent.run(RunContext(), {})
    assert result.success is False
    assert "boom" in (result.error or "")
