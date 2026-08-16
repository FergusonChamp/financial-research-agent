"""查询增强：规范化 + 预留 multi-query 接口。"""

from __future__ import annotations

import re


class QueryEnhancer:
    """v1：规范化查询；返回 list[str] 以便未来 multi-query / HyDE。"""

    async def enhance(self, query: str) -> list[str]:
        normalized = self.normalize(query)
        if not normalized:
            raise ValueError("query 不能为空")
        return [normalized]

    @staticmethod
    def normalize(query: str) -> str:
        text = (query or "").strip()
        text = re.sub(r"\s+", " ", text)
        # 去掉尾部重复标点（保留一个 ?!.）
        text = re.sub(r"([?!。？！.])\1+$", r"\1", text)
        text = re.sub(r"[?!。？！.]{2,}$", lambda m: m.group(0)[0], text)
        return text.strip()
