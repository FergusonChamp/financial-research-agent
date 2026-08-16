"""推荐组装路径示例（假图冒烟，可切换为真 LangGraph）。

演示：
- Session → RunContext.session_id → WorkflowRunner thread_id
- InMemoryCheckpointStore（自动 put）+ resume
- ToolExecutor（Whitelist + Guard）
- InMemory 短期记忆
- ResilientModelRouter 组装方式（本示例不发起真实 HTTP）
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from agent_base.agent_core.base import BaseAgent
from agent_base.agent_core.context import RunContext
from agent_base.assembly import build_whitelist_authz, filter_registry, load_agent_yaml
from agent_base.memory import InMemoryShortTermMemory
from agent_base.observability.logging import configure_logging, get_logger
from agent_base.observability.tracing import NoOpTracer
from agent_base.security.guard import AllowAllGuard, GuardResult
from agent_base.session import InMemorySessionStore, Session
from agent_base.tools.builtin import EchoTool
from agent_base.tools.executor import ToolExecutor
from agent_base.tools.registry import ToolRegistry
from agent_base.workflow import InMemoryCheckpointStore, WorkflowRunner

ROOT = Path(__file__).resolve().parents[2]
AGENT_YAML = ROOT / "configs" / "agents" / "minimal.yaml"


class _EchoGraph:
    """假图：无 langgraph 时冒烟。真项目请替换为 StateGraph.compile() 结果。"""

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


class SampleAgent(BaseAgent):
    def build_graph(self) -> Any:
        return _EchoGraph()


class LoggingGuard(AllowAllGuard):
    """示例：记录输入/输出检查（可替换为真实策略）。"""

    def __init__(self) -> None:
        self.events: list[str] = []

    async def check_input(self, ctx: RunContext, payload: Any) -> GuardResult:
        self.events.append("input")
        return await super().check_input(ctx, payload)

    async def check_output(self, ctx: RunContext, payload: Any) -> GuardResult:
        self.events.append("output")
        return await super().check_output(ctx, payload)


async def main() -> None:
    configure_logging()
    log = get_logger("recommended_assembly")

    metadata, config = load_agent_yaml(AGENT_YAML)
    log.info("agent_loaded", agent_id=metadata.id, model_alias=config.model_alias)

    # Session → RunContext.session_id
    sessions = InMemorySessionStore()
    session = await sessions.create(Session(tenant_id="sample", user_id="dev"))
    ctx = RunContext(
        tenant_id=session.tenant_id,
        user_id=session.user_id,
        session_id=session.id,
        permissions=["*"],
    )

    # Tools + authz + guard
    registry = ToolRegistry()
    registry.register(EchoTool())
    tools = filter_registry(registry, config.tool_whitelist)
    log.info("tools_filtered", names=[t.name for t in tools])

    guard = LoggingGuard()
    executor = ToolExecutor(
        registry,
        authorization=build_whitelist_authz(config),
        guard=guard,
    )
    tool_result = await executor.execute("echo", {"message": "ping"}, ctx)
    assert tool_result.success

    # Memory（生产可换 RedisShortTermMemory(RedisClient(...))）
    memory = InMemoryShortTermMemory()
    await memory.save("last_user", "hello framework", namespace=session.id)

    # Checkpoint + Runner（生产可换 RedisCheckpointStore）
    store = InMemoryCheckpointStore()
    runner = WorkflowRunner(checkpoint_store=store, tracer=NoOpTracer())

    agent = SampleAgent(
        metadata=metadata,
        config=config,
        workflow_runner=runner,
        tracer=NoOpTracer(),
        tool_registry=registry,
    )
    await agent.setup()

    # Guard：BaseAgent 不自动调用，宿主在 run 前后显式检查
    assert (await guard.check_input(ctx, {"message": "hello"})).allowed
    result = await agent.run(
        ctx,
        {"messages": [{"role": "user", "content": "hello framework"}], "metadata": {}},
    )
    assert result.success
    assert (await guard.check_output(ctx, result.output)).allowed

    # resume：invoke 已自动 put
    resumed = await runner.resume(agent.graph, session.id, ctx=ctx)
    log.info(
        "done",
        success=result.success,
        resumed_keys=list(resumed.keys()),
        memory_hits=len(await memory.search("hello", namespace=session.id)),
        guard_events=guard.events,
    )
    # ResilientModelRouter 推荐组装（需真实 Provider，此处仅注释）：
    # from agent_base.llm import ModelRouter, ResilientModelRouter, RetryPolicy, UsageCollector
    # router = ModelRouter.from_yaml("configs/models/routing.yaml", registry)
    # resilient = ResilientModelRouter(router, policy=RetryPolicy(fallback_aliases=["chat.local"]))


if __name__ == "__main__":
    asyncio.run(main())
