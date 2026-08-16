# 推荐组装示例

演示 Shared Kernel 推荐接线（假图冒烟，不依赖 Docker）：

```bash
pip install -e ".[dev]"
python examples/recommended_assembly/main.py
```

## 组装要点

1. `load_agent_yaml` → `AgentMetadata` + `AgentConfig`
2. `SessionStore.create` → `RunContext.session_id`（与 Runner `thread_id` 对齐）
3. `WorkflowRunner(checkpoint_store=...)`：invoke 成功后自动 `put`，可用 `resume`
4. `ToolExecutor(authorization=..., guard=...)`：authz → Guard → permission → timeout
5. 宿主在 `agent.run` 前后调用 `Guard.check_input` / `check_output`
6. 短期记忆：`InMemoryShortTermMemory`；生产换成 `RedisShortTermMemory(RedisClient(...))`

## 真 LangGraph 替换

将 `DemoAgent.build_graph()` 返回值换成 `StateGraph(...).compile()` 即可。  
官方 LangGraph checkpointer 与本库 `CheckpointStore` 是不同层：本库 Store 做业务 state 快照；真图可同时使用官方 checkpointer。

## Redis / Qdrant 生产后端

```python
from agent_base.storage import RedisClient, RedisSettings
from agent_base.session import RedisSessionStore
from agent_base.workflow import RedisCheckpointStore
from agent_base.memory import RedisShortTermMemory

redis = RedisClient(RedisSettings(url="redis://localhost:6379/0"))
sessions = RedisSessionStore(redis)
checkpoints = RedisCheckpointStore(redis)
memory = RedisShortTermMemory(redis)
```

检索：`pip install -e ".[retrieval]"` 后使用 `QdrantVectorRetriever`（见 docs/modules/retrieval.md）。
