# 贡献指南

1. 保持抽象轻薄（Protocol + registry）。
2. 不要把业务 Agent 图加入本仓库。
3. 提交 PR 前请运行：

```bash
pip install -e ".[dev]"
pytest -q tests/unit
ruff check .
```

4. 将重要决策记录在 `docs/adr/` 下。
5. 扩展 retrieval / memory / evaluation / security / storage 前，请先阅读 `docs/modules/` 中的模块边界。
