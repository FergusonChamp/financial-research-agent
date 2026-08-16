"""Graph 节点与 prompt asset 的绑定关系。"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class NodePromptBinding(BaseModel):
    """描述 graph node 与 prompt asset 的绑定关系。

    业务侧在节点执行前用本对象声明「该节点应注入哪条 prompt、
    用何变量渲染、以及进入 ContextBuilder 时的优先级」。
    """

    node_id: str
    prompt_id: str
    priority: int = 100
    variables: dict[str, Any] = Field(default_factory=dict)
