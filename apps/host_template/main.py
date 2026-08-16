"""FastAPI 宿主模板 — 可复制到业务 Agent 项目中使用。"""

from __future__ import annotations

import os
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from agent_base.agent_core.base import BaseAgent, RunResult
from agent_base.agent_core.config import AgentConfig
from agent_base.agent_core.context import RunContext
from agent_base.agent_core.metadata import AgentMetadata
from agent_base.observability.logging import configure_logging, get_logger
from agent_base.observability.tracing import NoOpTracer
from agent_base.security.auth import AllowAllAuth, Principal
from agent_base.security.guard import AllowAllGuard
from agent_base.security.permission import AllowAllPermissionChecker
from agent_base.workflow.runner import WorkflowRunner

configure_logging()
log = get_logger("host_template")

API_KEY = os.getenv("HOST_API_KEY", "dev-api-key")
auth_provider = AllowAllAuth()
permission_checker = AllowAllPermissionChecker()
# BaseAgent 不自动调用 Guard；宿主在 run 前后显式检查（见 run_agent）
run_guard = AllowAllGuard()


class _EchoGraph:
    async def ainvoke(
        self,
        state: dict[str, Any],
        config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        messages = list(state.get("messages") or [])
        last = messages[-1] if messages else {"content": ""}
        content = last.get("content", "") if isinstance(last, dict) else str(last)
        messages.append({"role": "assistant", "content": f"host-echo: {content}"})
        return {"messages": messages, "error": None, "metadata": {}}


class TemplateAgent(BaseAgent):
    def build_graph(self) -> Any:
        return _EchoGraph()


agent = TemplateAgent(
    metadata=AgentMetadata(id="template", name="Host Template Agent"),
    config=AgentConfig(),
    workflow_runner=WorkflowRunner(tracer=NoOpTracer()),
    tracer=NoOpTracer(),
)

app = FastAPI(
    title="Agent 宿主模板",
    description="业务 Agent 项目可复制的 FastAPI 宿主入口模板。",
    version="0.1.0",
)


class RunRequest(BaseModel):
    message: str
    session_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RunResponse(BaseModel):
    success: bool
    output: Any = None
    error: str | None = None
    trace_id: str | None = None
    request_id: str


async def require_principal(
    x_api_key: str | None = Header(default=None),
    x_tenant_id: str | None = Header(default=None),
) -> Principal:
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="无效的 API 密钥")
    principal = await auth_provider.authenticate(
        {"api_key": x_api_key or "", "tenant_id": x_tenant_id or "default"}
    )
    allowed = await permission_checker.check(principal, "agent.run", "template")
    if not allowed:
        raise HTTPException(status_code=403, detail="禁止访问")
    return principal


@app.on_event("startup")
async def startup() -> None:
    await agent.setup()
    log.info("agent_ready", agent_id=agent.metadata.id)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


PrincipalDep = Annotated[Principal, Depends(require_principal)]


@app.post("/agents/{agent_id}/runs", response_model=RunResponse)
async def run_agent(
    agent_id: str,
    body: RunRequest,
    principal: PrincipalDep,
) -> RunResponse:
    if agent_id != agent.metadata.id:
        raise HTTPException(status_code=404, detail="未知 Agent")
    ctx = RunContext(
        tenant_id=principal.tenant_id,
        user_id=principal.subject,
        session_id=body.session_id,
        permissions=principal.permissions,
        metadata=body.metadata,
    )
    payload = {"messages": [{"role": "user", "content": body.message}], "metadata": body.metadata}
    inbound = await run_guard.check_input(ctx, payload)
    if not inbound.allowed:
        raise HTTPException(status_code=400, detail=inbound.reason or "输入被 Guard 拒绝")

    result: RunResult = await agent.run(ctx, payload)
    outbound = await run_guard.check_output(ctx, result.output)
    if not outbound.allowed:
        raise HTTPException(status_code=400, detail=outbound.reason or "输出被 Guard 拒绝")

    return RunResponse(
        success=result.success,
        output=result.output,
        error=result.error,
        trace_id=result.trace_id,
        request_id=ctx.request_id,
    )
