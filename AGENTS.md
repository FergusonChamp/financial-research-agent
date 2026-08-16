# AGENTS.md — Financial Research Agent 项目约定

## 语言约定

- **代码标识符**（类名、函数名、变量名、模块名）保持英文。
- **注释、docstring、文档、异常说明文案**默认使用**中文**。
- 与外部协议相关的字面量（如 JSON 字段名、HTTP header、模型 role）保持英文。

## 定位

本项目是一个**独立的金融研究 Agent**，共享内核与业务应用放在同一仓库：

```text
src/
  agent_base/       # 共享内核：业务无关的 Agent runtime（生命周期、工具、存储、可观测性、LLM 路由）
  langgraph_rag/    # RAG 框架：图节点、检索、切块、记忆、评测
  rag_app/          # RAG Web：API / 前端 / Trace / Evaluation 看板
  financial_agent/  # 金融研究业务：LangGraph 图、领域提示词、产品工具
  research_api/     # 研究 workspace API
```

- 业务图用 **LangGraph** 构建，`financial_agent` 直接 `compile()` 图。
- `financial_agent` / `research_api` 依赖 `agent_base` 获取适配器、生命周期、工具、存储、可观测性。

## 边界原则

- **业务图节点、领域提示词、产品工具放进 `financial_agent`，不要下沉进 `agent_base`**。
- `agent_base` 保持业务无关，未来可复用于 SQL / Code / Tool Agent。
- `langgraph_rag` 放 RAG 专有逻辑（HyDE、CitationVerifier、chunk strategy），不放金融领域逻辑。

## 依赖规则

1. 仅从 `agent_base.*` 下的公开包导入。
2. 不要在 Agent 节点中直接调用 OpenAI / Anthropic SDK — 经 `ModelRouter` / `LLMProvider` 访问。
3. 在 `ToolRegistry` 中注册工具；涉及授权时通过 `ToolExecutor` 执行。
4. 在宿主边界处填充 `RunContext.tenant_id` / `user_id` / `trace_id`。
5. 优先扩展 `BaseAgentState` 字段；不要另起一套并行的状态协议。

## 可选能力

- LLM 韧性：优先使用 `ResilientModelRouter`；价目表示例见 `configs/models/prices.example.yaml`。
- 工具：实现 `ToolSpec`；执行器顺序为 authz → Guard → permission → timeout。
- 配置：用 `agent_base.assembly.load_agent_yaml` / `filter_registry`，勿在 BaseAgent 内偷偷调 LLM。
- 默认后端：`RedisSessionStore` / `RedisCheckpointStore` / `RedisShortTermMemory` / `QdrantVectorRetriever`。
- 组装参考：`examples/recommended_assembly/`。

## 阶段指引

- 核心路径：假图冒烟不依赖 Docker。
- 生产：安装 `[storage]` / `[retrieval]`，按需接 Redis / Qdrant（`docker compose up -d`）。
- 真图：`financial_agent` 的 LangGraph `compile()` 替换假图；官方 checkpointer 与 `agent_base.CheckpointStore` 分层使用。
