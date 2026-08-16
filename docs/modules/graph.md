# graph — 模块边界

## 提供

| 类型 | 职责 |
|------|------|
| `AgentState` | 扩展 `BaseAgentState`：`query` / `context_items` / `output` |
| `AgentNode` | 业务节点 ABC（`execute` → 部分 state 更新） |
| `LLMNode` | PromptInjector → ContextBuilder → ModelRouter |
| `RetrievalNode` | 可注入 `retrieve(query) -> list[ContextItem]` |
| `as_langgraph_node` | `AgentNode` → LangGraph async handler |

**不做**：`StateGraph` 创建 / compile、自定义调度、checkpoint、替代 LangGraph。

## 与 workflow 的边界

| 模块 | 职责 |
|------|------|
| `workflow` | `BaseAgentState`、`WorkflowRunner`、CheckpointStore |
| `graph` | 节点抽象与 handler 适配 |

状态字段优先扩展 `BaseAgentState`；`AgentState` 是其上的约定扩展，不是并行协议。

## 数据流

```text
LangGraph add_node(as_langgraph_node(RetrievalNode(...)))
        → context_items
LangGraph add_node(as_langgraph_node(LLMNode(...)))
        → PromptInjector → ContextBuilder → ModelRouter → output
```

业务检索接线示例（内核不 import langgraph_rag）：

```python
async def retrieve(query: str) -> list[ContextItem]:
    hits = await vector_retriever.retrieve(query, top_k=5)
    return vector_results_to_context_items(hits)

RetrievalNode("retrieve", retrieve=retrieve)
```
