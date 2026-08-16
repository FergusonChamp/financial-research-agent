# ADR 0001：轻薄 Shared Kernel，而非超级框架

## 状态

已接受

## 背景

多个 Agent 产品需要共享工程基础设施，但不希望替代 LangGraph。

## 决策

将 `agent-base` 作为 Shared Kernel 交付：适配器、生命周期、工具、存储、可观测性。
编排仍由业务仓库内的 LangGraph 承担。

## 后果

复用更快、锁定更低。跨项目重复部分图模式是可接受的。
