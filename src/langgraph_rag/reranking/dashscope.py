"""DashScope / 通义文本 rerank 适配器。"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from agent_base.llm.http_settings import build_httpx_timeout, load_llm_http_settings
from langgraph_rag.reranking.base import Reranker

RerankTransport = Callable[[str, list[str]], Awaitable[list[float]]]


class DashScopeReranker(Reranker):
    """调用 DashScope text-rerank；可注入 transport 便于单测。"""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gte-rerank",
        base_url: str = "https://dashscope.aliyuncs.com/api/v1",
        top_n: int | None = None,
        transport: RerankTransport | None = None,
    ) -> None:
        if not api_key and transport is None:
            raise ValueError("DashScopeReranker 需要 api_key 或 transport")
        self._api_key = api_key
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._top_n = top_n
        self._transport = transport

    @property
    def name(self) -> str:
        return "dashscope"

    async def rerank(self, query: str, documents: list[Any]) -> list[Any]:
        docs = list(documents or [])
        if not docs:
            return []
        q = (query or "").strip()
        texts: list[str] = []
        for d in docs:
            if hasattr(d, "content"):
                texts.append(str(getattr(d, "content", "") or ""))
            elif isinstance(d, dict):
                texts.append(str(d.get("content") or ""))
            else:
                texts.append(str(d))

        if self._transport is not None:
            scores = await self._transport(q, texts)
        else:
            scores = await self._call_api(q, texts)

        if len(scores) != len(docs):
            raise RuntimeError(
                f"rerank scores 数量 ({len(scores)}) 与 documents ({len(docs)}) 不一致"
            )

        paired = list(zip(docs, scores, strict=True))
        paired.sort(key=lambda x: float(x[1]), reverse=True)
        top_n = self._top_n if self._top_n is not None else len(paired)
        ranked: list[Any] = []
        for doc, score in paired[: max(0, top_n)]:
            if hasattr(doc, "model_copy"):
                ranked.append(doc.model_copy(update={"score": float(score)}))
            elif isinstance(doc, dict):
                item = dict(doc)
                item["score"] = float(score)
                ranked.append(item)
            else:
                ranked.append(doc)
        return ranked

    async def _call_api(self, query: str, documents: list[str]) -> list[float]:
        settings = load_llm_http_settings()
        url = f"{self._base_url}/services/rerank/text-rerank/text-rerank"
        payload = {
            "model": self._model,
            "input": {"query": query, "documents": documents},
            "parameters": {"return_documents": False},
        }
        if self._top_n is not None:
            payload["parameters"]["top_n"] = int(self._top_n)

        async with httpx.AsyncClient(
            timeout=build_httpx_timeout(settings.timeout_seconds),
            trust_env=settings.trust_env,
        ) as client:
            resp = await client.post(
                url,
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()

        # 兼容 output.results[{index, relevance_score}]
        results = (
            (data.get("output") or {}).get("results")
            or data.get("results")
            or []
        )
        by_index: dict[int, float] = {}
        for row in results:
            if not isinstance(row, dict):
                continue
            idx = int(row.get("index", len(by_index)))
            score = row.get("relevance_score", row.get("score", 0.0))
            by_index[idx] = float(score)
        return [by_index.get(i, 0.0) for i in range(len(documents))]
