"""OpenAI 兼容 Embeddings HTTP 客户端（/embeddings）。

自洽实现，不经 agent-base ModelRouter；供业务侧索引管线使用。
HTTP 稳健性复用 agent_base.llm.http_settings（trust_env / timeout / 瞬时重试）。
"""

from __future__ import annotations

import asyncio
from typing import Any

import httpx

from agent_base.llm.http_settings import (
    build_httpx_timeout,
    describe_proxy_status,
    endpoint_host,
    load_llm_http_settings,
)
from langgraph_rag.retrieval.embedding.base import BaseEmbedder

_RETRYABLE = (
    httpx.ConnectError,
    httpx.RemoteProtocolError,
    httpx.TimeoutException,
)
_BACKOFF_SECONDS = (1.0, 2.0)


class OpenAICompatibleEmbedder(BaseEmbedder):
    """调用 OpenAI 兼容 embeddings 端点；dimension 在构造时固定，避免隐式探测。"""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        dimension: int,
        base_url: str = "https://api.openai.com/v1",
        timeout: float | None = None,
        trust_env: bool | None = None,
        max_retries: int | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if dimension <= 0:
            raise ValueError("dimension 必须为正整数")
        if not model:
            raise ValueError("model 不能为空")
        settings = load_llm_http_settings()
        self._api_key = api_key
        self._model = model
        self._dimension = dimension
        self._base_url = base_url.rstrip("/")
        self._trust_env = settings.trust_env if trust_env is None else trust_env
        self._timeout_seconds = (
            settings.timeout_seconds if timeout is None else float(timeout)
        )
        self._max_retries = (
            settings.max_retries if max_retries is None else max(0, int(max_retries))
        )
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            base_url=self._base_url,
            timeout=build_httpx_timeout(self._timeout_seconds),
            trust_env=self._trust_env,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
        )

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def model_name(self) -> str:
        return self._model

    async def aclose(self) -> None:
        """关闭自建 httpx 客户端（注入的 client 由调用方负责）。"""
        if self._owns_client:
            await self._client.aclose()

    async def _post_embeddings(self, body: dict[str, Any]) -> httpx.Response:
        attempts = self._max_retries + 1
        last_error: BaseException | None = None
        host = endpoint_host(self._base_url)

        for i in range(attempts):
            try:
                return await self._client.post("/embeddings", json=body)
            except _RETRYABLE as exc:
                last_error = exc
                if i < attempts - 1:
                    delay = _BACKOFF_SECONDS[min(i, len(_BACKOFF_SECONDS) - 1)]
                    await asyncio.sleep(delay)
                    continue
                break

        proxy_status = describe_proxy_status(trust_env=self._trust_env)
        raise RuntimeError(
            f"Embedding request failed after {attempts} attempts.\n"
            f"Endpoint: {host}\n"
            f"Proxy environment: {proxy_status}"
        ) from last_error

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        body: dict[str, Any] = {
            "model": self._model,
            "input": texts,
            # 百炼 text-embedding-v3/v4 支持；与构造时 dimension 对齐
            "dimensions": self._dimension,
        }
        resp = await self._post_embeddings(body)
        if resp.status_code >= 400:
            detail = (resp.text or "")[:500]
            raise httpx.HTTPStatusError(
                f"embeddings HTTP {resp.status_code}: {detail}",
                request=resp.request,
                response=resp,
            )
        payload = resp.json()
        rows = payload.get("data")
        if not isinstance(rows, list):
            raise ValueError("embeddings 响应缺少 data 列表")

        # 按 index 排序，保证与输入一一对应
        sorted_rows = sorted(rows, key=lambda r: int(r.get("index", 0)))
        if len(sorted_rows) != len(texts):
            raise ValueError(
                f"embeddings 条数 ({len(sorted_rows)}) 与输入 ({len(texts)}) 不一致"
            )

        vectors: list[list[float]] = []
        for row in sorted_rows:
            vec = row.get("embedding")
            if not isinstance(vec, list):
                raise ValueError("embedding 字段缺失或类型错误")
            if len(vec) != self._dimension:
                raise ValueError(
                    f"向量维数 {len(vec)} 与配置 dimension={self._dimension} 不一致"
                )
            vectors.append([float(x) for x in vec])
        return vectors
