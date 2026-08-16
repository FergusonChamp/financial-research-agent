# Financial Research Agent

面向 **A 股上市公司** 的 Plan-Execute 金融研究 Agent。这是一个**独立项目**，把共享内核与业务应用放在同一仓库内：

- `src/agent_base` —— 共享内核（Agent runtime：生命周期、工具、存储、可观测性、LLM 路由）
- `src/langgraph_rag` / `src/rag_app` —— Agentic RAG 框架与 Web 应用
- `src/financial_agent` —— 金融研究业务（LangGraph 图、领域提示词、产品工具）
- `src/research_api` —— 研究 workspace API（Chat + Live Monitor + Evidence/Trace/Evaluation 看板）

默认检索后端为 **ashare_runtime**（AkShare 财务事实 + 巨潮披露），可选接入 `langgraph_rag`（`FINANCIAL_RAG_BACKEND=langgraph_rag`）。聚焦：

- Structured Planner（能力契约约束 metrics）
- Bounded Execution
- Evidence Ledger / FinancialFact
- Financial Calculator（确定性计算）
- Citation Verification / Answerability Gate

## 仓库结构

```text
Financial Research Agent/
├── src/
│   ├── agent_base/       # 共享内核（业务无关）
│   ├── langgraph_rag/    # RAG 框架（检索、切块、记忆、评测）
│   ├── rag_app/          # RAG Web 应用
│   ├── financial_agent/  # 金融研究业务（LangGraph 图 + 领域提示词 + 工具）
│   └── research_api/     # 研究 workspace API
├── frontend/             # research workspace 前端（Vite + TS）
├── configs/              # agent.yaml / models.yaml / prompts/ / models/
├── scripts/              # user_test_* 验收脚本 + RAG 运维脚本
├── data/                 # sample_docs + RAG 实验语料/评测题集
├── docs/                 # 架构与模块文档
├── tests/                # unit / integration / acceptance / live / evaluation
├── apps/ examples/ experiments/ evaluation/ logs/  # 内核示例与实验
├── pyproject.toml        # 单一项目依赖（含内核与业务）
├── docker-compose.yml    # postgres / redis / qdrant / minio
└── Makefile
```

## 安装

```bash
# 在 Financial Research Agent 目录
pip install -e ".[dev]"
# 可选：行情/估值兜底（Tushare，需 TUSHARE_TOKEN）
pip install -e ".[sources]"
# 可选：RAG 检索后端与向量库
pip install -e ".[retrieval]"
# 可选：Research Workspace UI
pip install -e ".[workspace,dev]"
```

### 可选数据源环境变量

| 变量 | 用途 |
|------|------|
| `DASHSCOPE_API_KEY` | DashScope（通义）LLM：规划 / 富化 / 报告生成 |
| `TUSHARE_TOKEN` | Tushare Pro：AkShare 股价失败时的日线/PE/PB 兜底 |
| `TAVILY_API_KEY` | Tavily：巨潮披露为空时的风险/定性检索兜底 |

主路径仍为 AkShare + 巨潮；缺 Token / 未安装 `tushare` 时写 warning 并降级，不硬失败整条研究。Tavily 使用已有 `httpx` 直调 REST，无需额外包。

## 运行

```bash
python -m financial_agent.runner "分析贵州茅台未来投资价值"
```

## Research Workspace UI

金融研究终端界面（Chat + Live Agent Monitor + Evidence / Calculation / Trace / Evaluation）。

```bash
cd frontend && npm install && npm run build && cd ..

# 启动 API（默认 http://127.0.0.1:8787 ，已构建时托管 frontend/dist）
$env:PYTHONPATH = "src"   # PowerShell
python -m research_api

# 开发时前端热更新（另开终端）
cd frontend
npm run dev   # http://127.0.0.1:5173 ，代理到 8787
```

主要路径：

- API adapter：`src/research_api/`
- Frontend：`frontend/`
- 端点：`POST /api/research`、`GET /api/research/{id}`、`/trace`、`/evidence`、`/evaluation`、`WS /ws/research`

## 测试

```bash
pytest -q -m "not live"   # 无网络单测 + 集成
pytest -q                 # 含 live（访问真实 AkShare/巨潮）
```

## 架构

单一 LangGraph：Intent → Planner → Bounded Executors → Evidence Ledger → Report → Verification → Quality Gate。

产品范围与 Non-goals 见 [`docs/product-scope.md`](docs/product-scope.md)。

多轮会话：API 请求携带 `session_id` / `conversation_id`，服务端持久化 STM/LTM 与 Workspace 上下文（开发默认 `.data/sessions/`）。

## RAG 框架（可选后端）

内核自带的 Agentic RAG 框架（Ingestion → Retrieval → Memory → Context Engineering → Tracing → Evaluation）详见仓库内 `src/langgraph_rag/` 与 [`docs/architecture.md`](docs/architecture.md)。默认后端 `ashare_runtime` 无需 Qdrant；切换 `langgraph_rag` 需 `pip install -e ".[retrieval]"` 并启动 `docker compose up -d qdrant`。
