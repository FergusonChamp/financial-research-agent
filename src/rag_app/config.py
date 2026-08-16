"""应用进程内状态；不污染 RagRuntimeConfig 类定义。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agent_base.session.memory_store import InMemorySessionStore
from langgraph_rag.memory import ConversationMemoryAdapter
from langgraph_rag.runtime.config import RagRuntimeConfig
from rag_app.chunk_params import INDEX_CHUNK_COLLECTIONS

NODE_ORDER = (
    "router",
    "load_memory",
    "query_enhancer",
    "retrieval",
    "rerank",
    "context",
    "generation",
    "verification",
    "direct_answer",
    "save_memory",
)

# 对外友好时间线标签（前端亦可映射）
NODE_LABELS = {
    "router": "Query Analysis",
    "load_memory": "Memory",
    "query_enhancer": "Query Analysis",
    "retrieval": "Retrieval",
    "rerank": "Retrieval",
    "context": "Context Assembly",
    "generation": "Generation",
    "verification": "Generation",
    "direct_answer": "Direct Answer",
    "save_memory": "Memory",
}

PRIMARY_TIMELINE = (
    "Query Analysis",
    "Retrieval",
    "Context Assembly",
    "Generation",
)

CHUNK_STRATEGIES = ("recursive", "semantic", "parent_child")
ALLOWED_RETRIEVAL = ("dense", "bm25", "hybrid", "hyde", "multi_query")
ALLOWED_RERANKER = ("passthrough", "dashscope")

# Stage A 默认参数 → 预建实验库（切分策略切换 = 换 collection）
DEFAULT_CHUNK_COLLECTIONS: dict[str, str] = dict(INDEX_CHUNK_COLLECTIONS)

PREPARE_INDEXES_HINT = "python scripts/prepare_indexes.py"


def normalize_chunk_strategy(value: str | None) -> str:
    key = (value or "recursive").strip().lower().replace("-", "_")
    if key not in CHUNK_STRATEGIES:
        raise ValueError(
            f"chunk_strategy 须为 {'|'.join(CHUNK_STRATEGIES)}；收到 {value!r}"
        )
    return key


def normalize_retrieval_strategy(value: str | None) -> str:
    key = (value or "dense").strip().lower().replace("-", "_")
    if key not in ALLOWED_RETRIEVAL:
        raise ValueError(
            f"retrieval_strategy 须为 {'|'.join(ALLOWED_RETRIEVAL)}；收到 {value!r}"
        )
    return key


def normalize_reranker(value: str | None) -> str:
    key = (value or "passthrough").strip().lower()
    if key in {"", "none", "off"}:
        key = "passthrough"
    if key not in ALLOWED_RERANKER:
        raise ValueError(
            f"reranker 须为 {'|'.join(ALLOWED_RERANKER)}；收到 {value!r}"
        )
    return key


def env_fallback_collection(runtime: RagRuntimeConfig | None = None) -> str:
    """日常库回退名（常为 langgraph_rag_chunks）。"""
    cfg = runtime or RagRuntimeConfig.from_env()
    return cfg.qdrant_collection


def resolve_collection_for_strategy(
    strategy: str,
    names: set[str],
    *,
    fallback: str | None = None,
) -> tuple[str, bool]:
    """优先 rag_exp_*；recursive 可回退到环境默认 collection。

    返回 (collection_name, ready)。
    """
    key = normalize_chunk_strategy(strategy)
    preferred = DEFAULT_CHUNK_COLLECTIONS[key]
    if preferred in names:
        return preferred, True
    fb = fallback or env_fallback_collection()
    if key == "recursive" and fb and fb in names:
        return fb, True
    return preferred, False


def default_collection_for_chunk(strategy: str) -> str:
    return DEFAULT_CHUNK_COLLECTIONS[normalize_chunk_strategy(strategy)]


def probe_collection_names(
    *,
    runtime: RagRuntimeConfig | None = None,
    client: Any | None = None,
) -> set[str]:
    """列出 Qdrant collection 名；连接失败抛出异常。"""
    names: set[str] = set()
    cfg = runtime or RagRuntimeConfig.from_env()
    qclient = client
    if qclient is None:
        from qdrant_client import QdrantClient

        qclient = QdrantClient(
            url=cfg.qdrant_url,
            api_key=cfg.qdrant_api_key,
            check_compatibility=False,
        )
    if not hasattr(qclient, "get_collections"):
        return names
    cols = qclient.get_collections()
    collections = getattr(cols, "collections", cols) or []
    for item in collections:
        name = getattr(item, "name", None)
        if name:
            names.add(str(name))
    return names


@dataclass
class AppState:
    """当前会话的知识库与检索参数。"""

    chunk_strategy: str = "recursive"
    retrieval_strategy: str = "dense"
    reranker: str = "passthrough"
    top_k: int = 5
    expand_parent_context: bool | None = None
    temperature: float | None = None
    max_context_length: int | None = None
    document_count: int | None = None
    chunk_count: int | None = None
    collection: str | None = None
    source: str = "default"
    session_store: InMemorySessionStore = field(default_factory=InMemorySessionStore)
    conversations: dict[str, list[dict[str, str]]] = field(default_factory=dict)
    # 进程级 STM：跨消息复用，避免每轮 create_rag_runner 丢记忆
    conversation_memory: ConversationMemoryAdapter = field(
        default_factory=ConversationMemoryAdapter
    )
    # 测试可注入；生产由 ensure_default_collection 探测
    _known_collections: set[str] | None = field(default=None, repr=False)

    @property
    def active_collection(self) -> str:
        """当前问答使用的 Qdrant collection（含 recursive 回退）。"""
        names = self._known_collections
        if names is None:
            return default_collection_for_chunk(self.chunk_strategy)
        coll, _ = resolve_collection_for_strategy(
            self.chunk_strategy,
            names,
            fallback=env_fallback_collection(),
        )
        return coll

    def ensure_default_collection(
        self,
        *,
        names: set[str] | None = None,
        runtime: RagRuntimeConfig | None = None,
        client: Any | None = None,
        refresh: bool = False,
    ) -> str:
        """解析 active_collection。

        - 传入 names：直接使用
        - refresh=True 或尚未探测：重新探测 Qdrant
        - 否则复用缓存（探测失败时保留旧缓存）
        """
        if names is not None:
            self._known_collections = set(names)
        elif refresh or self._known_collections is None:
            try:
                self._known_collections = probe_collection_names(
                    runtime=runtime, client=client
                )
            except Exception:  # noqa: BLE001
                if self._known_collections is None:
                    self._known_collections = set()
        coll, _ = resolve_collection_for_strategy(
            self.chunk_strategy,
            self._known_collections or set(),
            fallback=env_fallback_collection(runtime),
        )
        self.collection = coll
        self.source = "default"
        return coll

    def apply_session_updates(self, updates: dict) -> None:
        """应用会话覆盖（API / WS）；非法值抛 ValueError。"""
        if "chunk_strategy" in updates and updates["chunk_strategy"] is not None:
            self.chunk_strategy = normalize_chunk_strategy(
                str(updates["chunk_strategy"])
            )
        if "retrieval_strategy" in updates and updates["retrieval_strategy"] is not None:
            self.retrieval_strategy = normalize_retrieval_strategy(
                str(updates["retrieval_strategy"])
            )
        if "reranker" in updates and updates["reranker"] is not None:
            self.reranker = normalize_reranker(str(updates["reranker"]))
        if "top_k" in updates and updates["top_k"] is not None:
            self.top_k = max(1, int(updates["top_k"]))
        if "temperature" in updates and updates["temperature"] is not None:
            self.temperature = float(updates["temperature"])
        if "max_context_length" in updates and updates["max_context_length"] is not None:
            self.max_context_length = int(updates["max_context_length"])
        if "expand_parent_context" in updates:
            val = updates["expand_parent_context"]
            if val is None:
                self.expand_parent_context = None
            else:
                self.expand_parent_context = bool(val)
        self.ensure_default_collection()

    def build_rag_config(self) -> RagRuntimeConfig:
        """基于环境默认值覆盖当前 collection / top_k 等。"""
        collection = self.ensure_default_collection()
        base = RagRuntimeConfig.from_env()
        strategy = normalize_chunk_strategy(self.chunk_strategy)
        retrieval = normalize_retrieval_strategy(self.retrieval_strategy)
        if self.expand_parent_context is None:
            expand = strategy == "parent_child"
        else:
            expand = bool(self.expand_parent_context)
        updates: dict = {
            "qdrant_collection": collection,
            "top_k": max(1, int(self.top_k)),
            "retrieval_strategy": retrieval,
            "reranker": normalize_reranker(self.reranker),
            "chunk_strategy": strategy,
            "trace_enabled": True,
            "expand_parent_context": expand,
        }
        if self.temperature is not None:
            updates["temperature"] = float(self.temperature)
        if self.max_context_length is not None:
            updates["max_context_length"] = int(self.max_context_length)
        return base.model_copy(update=updates)


_STATE = AppState()


def get_app_state() -> AppState:
    """返回进程单例；仅在尚未探测时同步访问 Qdrant。

    状态刷新由 /api/status（build_status_payload）负责，避免在
    WebSocket/async chat 热路径上每次阻塞探测。
    """
    state = _STATE
    if state._known_collections is None:
        state.ensure_default_collection(refresh=True)
    else:
        state.ensure_default_collection(refresh=False)
    return state


def reset_app_state_for_tests() -> AppState:
    """测试用：重置单例（不自动绑定 env，便于断言）。"""
    global _STATE
    _STATE = AppState()
    return _STATE
