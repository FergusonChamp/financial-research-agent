"""最小 Agent 示例 — 验证 BaseAgent + WorkflowRunner + tools 路径。"""

from __future__ import annotations

import asyncio
from typing import Any

from agent_base.agent_core.base import BaseAgent
from agent_base.agent_core.config import AgentConfig
from agent_base.agent_core.context import RunContext
from agent_base.agent_core.metadata import AgentMetadata
from agent_base.observability.logging import configure_logging, get_logger
from agent_base.observability.tracing import NoOpTracer
from agent_base.tools.builtin import EchoTool
from agent_base.tools.registry import ToolRegistry
from agent_base.workflow.runner import WorkflowRunner


class _FakeGraph:
    """在未安装 langgraph 时，用于替代已编译 LangGraph 的占位实现。"""

    async def ainvoke(
        self,
        state: dict[str, Any],
        config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        messages = list(state.get("messages") or [])
        last = messages[-1] if messages else {"content": ""}
        content = last.get("content", "") if isinstance(last, dict) else str(last)
        messages.append({"role": "assistant", "content": f"echo: {content}"})
        return {"messages": messages, "error": None, "metadata": {"graph": "fake"}}


class MinimalAgent(BaseAgent):
    def build_graph(self) -> Any:
        return _FakeGraph()


async def main() -> None:
    configure_logging()
    log = get_logger("minimal_agent")

    registry = ToolRegistry()
    registry.register(EchoTool())

    agent = MinimalAgent(
        metadata=AgentMetadata(
            id="minimal-echo",
            name="Minimal Echo Agent",
            capabilities=["chat"],
        ),
        config=AgentConfig(tool_whitelist=["echo"]),
        tool_registry=registry,
        workflow_runner=WorkflowRunner(tracer=NoOpTracer()),
        tracer=NoOpTracer(),
    )
    await agent.setup()

    ctx = RunContext(tenant_id="demo", user_id="dev")
    result = await agent.run(
        ctx,
        {"messages": [{"role": "user", "content": "hello framework"}], "metadata": {}},
    )
    log.info("run_finished", success=result.success, output=result.output, error=result.error)
    print(result)


if __name__ == "__main__":
    asyncio.run(main())
