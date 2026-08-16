"""内存版提示词注册表（支持版本与渲染）。"""

from __future__ import annotations

from typing import Any

from agent_base.prompt.template import PromptTemplate
from agent_base.prompt.version import PromptVersion


class PromptRegistry:
    """按 id 注册提示词，支持多版本；默认取最新版本。"""

    def __init__(self) -> None:
        # id -> version -> PromptVersion（插入顺序即版本先后）
        self._items: dict[str, dict[str, PromptVersion]] = {}

    def register(
        self,
        template: PromptTemplate,
        *,
        version: str = "1",
        metadata: dict[str, Any] | None = None,
    ) -> PromptVersion:
        pv = PromptVersion(version=version, template=template, metadata=dict(metadata or {}))
        bucket = self._items.setdefault(template.id, {})
        bucket[version] = pv
        return pv

    def get(self, prompt_id: str, version: str | None = None) -> PromptTemplate:
        bucket = self._items.get(prompt_id)
        if not bucket:
            raise KeyError(f"未知提示词: {prompt_id}")
        if version is None:
            # 取最后注册的版本作为 latest
            last_key = next(reversed(bucket))
            return bucket[last_key].template
        if version not in bucket:
            raise KeyError(f"提示词 {prompt_id} 不存在版本: {version}")
        return bucket[version].template

    def get_version(self, prompt_id: str, version: str) -> PromptVersion:
        bucket = self._items.get(prompt_id)
        if not bucket or version not in bucket:
            raise KeyError(f"提示词版本不存在: {prompt_id}@{version}")
        return bucket[version]

    def list(self, prompt_id: str | None = None) -> list[str]:
        if prompt_id is None:
            return sorted(self._items)
        bucket = self._items.get(prompt_id) or {}
        return list(bucket.keys())

    def render(
        self,
        prompt_id: str,
        values: dict[str, Any] | None = None,
        *,
        version: str | None = None,
    ) -> str:
        return self.get(prompt_id, version=version).render(values)
