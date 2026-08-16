"""提示词模板定义。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class PromptTemplate:
    """
    提示词模板。

    template 使用简单 `{var}` 占位符，不引入 Jinja。
    """

    id: str
    name: str
    template: str
    variables: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def render(self, values: dict[str, Any] | None = None) -> str:
        """用给定变量渲染模板；缺失变量保留原占位符。"""
        data = values or {}
        result = self.template
        for key in self.variables or list(data.keys()):
            placeholder = "{" + key + "}"
            if key in data:
                result = result.replace(placeholder, str(data[key]))
        # 也替换未在 variables 列表中声明但传入的键
        for key, value in data.items():
            result = result.replace("{" + key + "}", str(value))
        return result
