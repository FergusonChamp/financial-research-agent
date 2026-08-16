# prompt — 模块边界

## 提供

| 类型 | 职责 |
|------|------|
| `PromptTemplate` | id / name / template / variables；`{var}` 简单替换 |
| `PromptVersion` | 版本快照 |
| `PromptRegistry` | 注册 / 按版本获取 / 渲染；默认 latest |

不绑定 Langfuse；不引入 Jinja。

## 扩展

- 业务侧可实现基于文件或 Langfuse 的 Registry
- 复杂模板引擎由业务项目自行引入
- 节点级注入请用 `agent_base.prompt_injection.PromptInjector`（本包不依赖 context）
