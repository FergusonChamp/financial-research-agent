"""离线 FakeEmbedder：确定性伪向量，供单测与无 API Key 场景。"""

from __future__ import annotations

import hashlib
import struct

from langgraph_rag.retrieval.embedding.base import BaseEmbedder


class FakeEmbedder(BaseEmbedder):
    """基于文本 hash 生成固定维度伪向量，同输入同输出，不访问网络。"""

    def __init__(self, *, dimension: int = 8, model_name: str = "fake") -> None:
        if dimension <= 0:
            raise ValueError("dimension 必须为正整数")
        self._dimension = dimension
        self._model_name = model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def model_name(self) -> str:
        return self._model_name

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return [self._vectorize(text) for text in texts]

    def _vectorize(self, text: str) -> list[float]:
        """用 SHA256 派生确定性浮点向量，落在 [-1, 1)。"""
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        values: list[float] = []
        # 需要足够字节；不够则滚动再 hash
        raw = digest
        while len(raw) < self._dimension * 4:
            raw += hashlib.sha256(raw).digest()
        for i in range(self._dimension):
            (unsigned,) = struct.unpack_from(">I", raw, i * 4)
            # 映射到 [-1, 1)
            values.append((unsigned / 0xFFFFFFFF) * 2.0 - 1.0)
        return values
