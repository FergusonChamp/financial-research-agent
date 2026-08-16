# Financial Research Agent — 产品范围与 Non-goals

## In Scope（范围内）

- **标的范围**：仅中国 A 股上市公司（沪深京）。
- **研究形态**：问题驱动的 Plan–Execute–Verify 研究助手。
- **数据**：公开财务摘要、三大报表字段（可得时）、巨潮披露/年报文本、市场快照估值。
- **能力**：实体识别、结构化计划、有界执行、Evidence Ledger、确定性财务计算、引用校验、结构化报告、Workspace 多轮会话（session 级）。
- **输出**：可追溯的研究摘要与证据链；可降级（degraded）说明数据缺口。

## Non-goals（明确不做）

- **非实时交易行情**、盘口/毫秒级行情、盘中信号。
- **不提供买卖推荐**、目标价投资建议或收益承诺。
- **不自动下单 / 自动交易**，不对接券商交易通道。
- **不多 Agent 协作编排**（无独立 Research/Valuation/Risk Agent 舰队）；单图 Plan-Execute 即可。
- **Reflection/重试有上限**（`max_retries`），不无限自我反思。
- **无用户权限体系 / 多租户 / SaaS 计费**；按已声明范围不建设 IAM。
- **不保证替代持牌投顾**；输出仅供研究辅助。

## 检索架构声明

- **默认生产检索**：`ashare_runtime`（AkShare 结构化事实 + 巨潮披露）。
- **可选**：`FINANCIAL_RAG_BACKEND=langgraph_rag` 并注入上游 `RetrievalStrategy` 时接入向量 RAG。
- README / UI 宣称能力必须与上述后端一致，不以测试假数据伪装生产检索。

## 验收样本（最低）

贵州茅台、招商银行、宁德时代、比亚迪、中芯国际、恒瑞医药、美的集团；并扩展跨行业样本。
