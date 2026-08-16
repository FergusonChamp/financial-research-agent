"""LLMProvider 协议 — 唯一允许调用外部模型 SDK 的模块。"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol, runtime_checkable

from agent_base.llm.types import ChatRequest, ChatResult, EmbeddingRequest, EmbeddingResult


@runtime_checkable
class LLMProvider(Protocol):
    """所有模型后端统一的 chat / embed 接口。"""

    name: str

    async def achat(self, request: ChatRequest) -> ChatResult:
        """非流式聊天补全。"""
        ...

    async def aembed(self, request: EmbeddingRequest) -> EmbeddingResult:
        """为一段或多段文本生成嵌入向量。"""
        ...

    async def astream(self, request: ChatRequest) -> AsyncIterator[ChatResult]:
        """可选流式输出；默认实现可只产出一个最终分片。"""
        ...

    async def aclose(self) -> None:
        """释放 HTTP 客户端 / 连接。"""
        ...
