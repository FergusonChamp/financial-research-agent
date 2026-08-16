"""检查 RAG 运行环境：API Key、Qdrant 连通性、collection。

失败以非 0 退出并打印明确错误；不 silent fail。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agent_base.llm.providers.qwen import resolve_qwen_api_key  # noqa: E402
from langgraph_rag.runtime.config import RagRuntimeConfig  # noqa: E402


def _fail(msg: str) -> int:
    print(f"ERROR: {msg}", file=sys.stderr)
    return 1


def main() -> int:
    config = RagRuntimeConfig.from_env()
    print(f"qdrant_url={config.qdrant_url}")
    print(f"qdrant_collection={config.qdrant_collection}")
    print(f"embedding_model={config.embedding_model} dim={config.embedding_dimension}")
    print(f"model_alias={config.model_alias} chat_model={config.chat_model}")

    if not resolve_qwen_api_key():
        return _fail(
            "未找到 API Key。请设置 dashscope.api_key"
            "（或 DASHSCOPE_API_KEY / QWEN_API_KEY）。"
        )
    print("OK: API Key 已配置")

    try:
        from qdrant_client import QdrantClient
    except ImportError:
        return _fail(
            "未安装 qdrant-client。请执行: pip install 'agent-base[retrieval]'"
        )

    try:
        client = QdrantClient(url=config.qdrant_url, api_key=config.qdrant_api_key)
        cols = client.get_collections()
    except Exception as exc:  # noqa: BLE001 — CLI 汇总错误即可
        return _fail(f"无法连接 Qdrant ({config.qdrant_url}): {exc}")

    names: set[str] = set()
    for item in getattr(cols, "collections", None) or []:
        name = getattr(item, "name", None)
        if name:
            names.add(str(name))

    if config.qdrant_collection not in names:
        return _fail(
            f"collection {config.qdrant_collection!r} 不存在。"
            "请先按相同 embedding_model/dimension 索引入库后再运行 RAG。"
        )
    print(f"OK: collection {config.qdrant_collection!r} 存在")

    try:
        info = client.get_collection(config.qdrant_collection)
        points = getattr(info, "points_count", None)
        if points is None:
            points = getattr(getattr(info, "result", None), "points_count", None)
        if points is not None and int(points) == 0:
            print(
                "WARN: collection 内 points_count=0，检索结果可能为空。",
                file=sys.stderr,
            )
        elif points is not None:
            print(f"OK: points_count={points}")
    except Exception as exc:  # noqa: BLE001
        print(f"WARN: 无法读取 points_count: {exc}", file=sys.stderr)

    print("环境检查通过。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
