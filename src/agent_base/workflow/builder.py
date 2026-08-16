"""轻量的图校验 / 回调挂载辅助。"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


class GraphBuilder:
    """
    围绕已构建 LangGraph 的可选辅助。

    不发明新的编排 DSL — 调用方仍用 LangGraph 构建图。
    """

    def __init__(self, graph: Any) -> None:
        self.graph = graph
        self._callbacks: list[Any] = []

    def add_callback(self, callback: Any) -> GraphBuilder:
        self._callbacks.append(callback)
        return self

    def validate(self) -> None:
        if self.graph is None:
            raise ValueError("图为 None")
        for method in ("ainvoke", "invoke"):
            if not hasattr(self.graph, method) and not hasattr(self.graph, "astream"):
                continue
        if not any(hasattr(self.graph, m) for m in ("ainvoke", "invoke", "astream")):
            raise ValueError("图必须提供 ainvoke/invoke/astream")

    def run_config(self, base: dict[str, Any] | None = None) -> dict[str, Any]:
        cfg = dict(base or {})
        if self._callbacks:
            existing = list(cfg.get("callbacks") or [])
            existing.extend(self._callbacks)
            cfg["callbacks"] = existing
        return cfg

    def compile_passthrough(self, compiler: Callable[[], Any] | None = None) -> Any:
        """若传入 StateGraph 编译可调用对象则调用；否则原样返回图。"""
        if compiler is not None:
            self.graph = compiler()
        self.validate()
        return self.graph
