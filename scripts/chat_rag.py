"""交互式 RAG CLI Chat（应用适配器；不改 RAGRunner / 图逻辑）。

用法:
  python scripts/chat_rag.py
  RAG_SHOW_SOURCES=true python scripts/chat_rag.py
  RAG_TRACE=true python scripts/chat_rag.py
  RAG_DEBUG=true python scripts/chat_rag.py
"""

from __future__ import annotations

import asyncio
import os
import re
import sys
from pathlib import Path
from typing import Any, TextIO

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

try:
    from agent_base.tracing import TraceCollector  # noqa: E402
    from langgraph_rag.runtime import RagRuntimeConfig, create_rag_runner  # noqa: E402
except ImportError as exc:
    msg = str(exc)
    if "langgraph" in msg.lower():
        print(
            "缺少依赖 langgraph。请先执行:\n"
            '  pip install -e ".[workflow,retrieval]"',
            file=sys.stderr,
        )
        raise SystemExit(1) from exc
    raise

BANNER = """\
================================
 LangGraph RAG Chat
 type 'exit' to quit
================================"""

_EXIT_COMMANDS = frozenset({"exit", "quit"})


def parse_show_sources(raw: str | None = None) -> bool:
    """解析 RAG_SHOW_SOURCES 环境变量。"""
    value = (raw if raw is not None else os.getenv("RAG_SHOW_SOURCES", "")).strip().lower()
    return value in {"1", "true", "yes", "on"}


def parse_show_trace(raw: str | None = None) -> bool:
    """解析 RAG_TRACE 环境变量。"""
    value = (raw if raw is not None else os.getenv("RAG_TRACE", "")).strip().lower()
    return value in {"1", "true", "yes", "on"}


def parse_show_debug(raw: str | None = None) -> bool:
    """解析 RAG_DEBUG 环境变量。"""
    value = (raw if raw is not None else os.getenv("RAG_DEBUG", "")).strip().lower()
    return value in {"1", "true", "yes", "on"}


def _span_by_name(trace: Any, name: str) -> Any | None:
    return next((s for s in (trace.spans or []) if s.name == name), None)


def _chunk_source_line(chunk: Any, index: int) -> str:
    """将 retrieved_chunks 项格式化为单行元数据。"""
    if isinstance(chunk, dict):
        chunk_id = chunk.get("chunk_id", "")
        score = chunk.get("score", "")
        metadata = chunk.get("metadata") or {}
    else:
        chunk_id = getattr(chunk, "chunk_id", "")
        score = getattr(chunk, "score", "")
        metadata = getattr(chunk, "metadata", None) or {}
    if not isinstance(metadata, dict):
        metadata = {}
    source_path = metadata.get("source_path", "")
    section_title = metadata.get("section_title", "")
    return (
        f"  [{index}] chunk_id={chunk_id} score={score}"
        f" source_path={source_path} section_title={section_title}"
    )


def format_sources(retrieved_chunks: list[Any] | None) -> str:
    """格式化检索来源元数据（不改变答案正文）。"""
    if not retrieved_chunks:
        return "Sources: (none)"
    lines = ["Sources:"]
    for i, chunk in enumerate(retrieved_chunks, start=1):
        lines.append(_chunk_source_line(chunk, i))
    return "\n".join(lines)


def format_trace_summary(trace: Any) -> str:
    """将 TraceRecord 格式化为 CLI 摘要。"""
    lines = [
        "================================",
        "Trace",
        "================================",
        "",
        "Retrieval:",
    ]
    retrieval = _span_by_name(trace, "retrieval")
    if retrieval and isinstance(retrieval.output, dict):
        chunks = retrieval.output.get("retrieved_chunks") or []
        if not chunks:
            lines.append("  (none)")
        for i, c in enumerate(chunks, start=1):
            if isinstance(c, dict):
                lines.append(
                    f"  [{i}] chunk {c.get('chunk_id', '')}"
                    f"  score {c.get('score', '')}"
                    f"  source {c.get('source_path', '')}"
                )
            else:
                lines.append(f"  [{i}] {c}")
    else:
        lines.append("  (no retrieval span)")

    lines.append("")
    lines.append("Generation:")
    generation = _span_by_name(trace, "generation")
    model = ""
    if generation:
        model = (generation.metadata or {}).get("model_alias", "")
    lines.append(f"  model={model or '(unknown)'}")

    lines.append("")
    lines.append("Latency:")
    total_ms = 0.0
    for s in trace.spans or []:
        if s.duration_ms is not None:
            total_ms += float(s.duration_ms)
            lines.append(f"  {s.name}: {s.duration_ms:.1f} ms")
    lines.append(f"  total_spans: {total_ms:.1f} ms")
    lines.append(f"  status: {getattr(trace, 'status', '')}")
    return "\n".join(lines)


def format_debug_panel(trace: Any, result: dict[str, Any] | None = None) -> str:
    """Debug panel：Router / Query enhancement / Retrieved / Rerank / Model / Verification。"""
    result = result or {}
    meta = getattr(trace, "metadata", None) or {}
    lines = [
        "================================",
        "Debug Panel",
        "================================",
    ]

    router = _span_by_name(trace, "router")
    lines.append("")
    lines.append("Router:")
    if router and isinstance(router.output, dict):
        lines.append(f"  need_rag={router.output.get('need_rag')}")
        lines.append(f"  reason={router.output.get('reason')}")
    else:
        lines.append("  (n/a)")

    enhance = _span_by_name(trace, "query_enhancer")
    lines.append("")
    lines.append("Query enhancement:")
    if enhance and isinstance(enhance.output, dict):
        queries = enhance.output.get("rewritten_queries") or []
        lines.append(f"  rewritten_queries={queries}")
    else:
        lines.append("  (n/a)")
    lines.append(f"  retrieval_method={meta.get('retrieval_method', '(n/a)')}")
    lines.append(f"  chunk_strategy={meta.get('chunk_strategy', '(n/a)')}")

    retrieval = _span_by_name(trace, "retrieval")
    lines.append("")
    lines.append("Retrieved chunks:")
    if retrieval and isinstance(retrieval.output, dict):
        chunks = retrieval.output.get("retrieved_chunks") or []
        if not chunks:
            lines.append("  (none)")
        for i, c in enumerate(chunks[:10], start=1):
            if isinstance(c, dict):
                lines.append(
                    f"  [{i}] {c.get('chunk_id', '')} score={c.get('score', '')}"
                    f" source={c.get('source_path', '')}"
                )
            else:
                lines.append(f"  [{i}] {c}")
        if len(chunks) > 10:
            lines.append(f"  ... (+{len(chunks) - 10} more)")
    else:
        lines.append("  (n/a)")

    rerank = _span_by_name(trace, "rerank")
    lines.append("")
    lines.append("Rerank result:")
    lines.append(f"  reranker={meta.get('reranker', '(n/a)')}")
    if rerank and isinstance(rerank.output, dict):
        lines.append(
            f"  input_count={rerank.output.get('input_count')} "
            f"output_count={rerank.output.get('output_count')}"
        )
    else:
        lines.append("  (n/a)")

    generation = _span_by_name(trace, "generation")
    lines.append("")
    lines.append("Generation model:")
    model = ""
    if generation:
        model = (generation.metadata or {}).get("model_alias", "")
    lines.append(f"  model_alias={model or '(unknown)'}")

    verification = _span_by_name(trace, "verification")
    lines.append("")
    lines.append("Verification:")
    if verification and isinstance(verification.output, dict):
        lines.append(f"  verified={verification.output.get('verified')}")
        lines.append(f"  reason={verification.output.get('reason')}")
        conf = verification.output.get("confidence")
        if conf is None:
            conf = meta.get("verification_confidence")
        lines.append(f"  confidence={conf}")
    else:
        reason = str(result.get("verification_result") or "")
        match = re.search(r"confidence=([0-9.]+)", reason)
        lines.append(f"  verified={result.get('verified')}")
        lines.append(f"  reason={reason or '(n/a)'}")
        lines.append(f"  confidence={match.group(1) if match else '(n/a)'}")

    lines.append("")
    lines.append(f"final_context_count={meta.get('final_context_count', '(n/a)')}")
    return "\n".join(lines)


async def ask_once(
    runner: Any,
    query: str,
    *,
    show_sources: bool,
) -> tuple[str, str | None]:
    """执行一轮问答。

    有 TraceCollector 时走 runner.run（落盘）；仅 show_sources 时仍可用 graph 取 chunks。
    """
    has_collector = isinstance(
        getattr(runner, "_collector", None), TraceCollector
    )
    if show_sources and not has_collector:
        result = await runner._graph.ainvoke({"query": str(query).strip()})
        answer = result.get("answer")
        if answer is None:
            raise RuntimeError("图执行未产生 answer")
        return str(answer), format_sources(result.get("retrieved_chunks"))

    answer = await runner.run(query)
    sources: str | None = None
    if show_sources:
        trace = getattr(runner, "last_trace", None)
        chunks = None
        if trace is not None:
            retrieval = _span_by_name(trace, "retrieval")
            if retrieval and isinstance(retrieval.output, dict):
                raw = retrieval.output.get("retrieved_chunks") or []
                chunks = [
                    {
                        "chunk_id": c.get("chunk_id", "") if isinstance(c, dict) else "",
                        "score": c.get("score", "") if isinstance(c, dict) else "",
                        "metadata": {
                            "source_path": (
                                c.get("source_path", "") if isinstance(c, dict) else ""
                            )
                        },
                    }
                    for c in raw
                ]
        sources = format_sources(chunks)
    return str(answer), sources


async def chat_loop(
    runner: Any,
    *,
    show_sources: bool = False,
    show_trace: bool = False,
    show_debug: bool = False,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
) -> int:
    """交互循环；可注入 stdin/stdout 便于单测。"""
    inn = stdin if stdin is not None else sys.stdin
    out = stdout if stdout is not None else sys.stdout

    print(BANNER, file=out)
    print(file=out)

    while True:
        try:
            print("You: ", end="", file=out, flush=True)
            line = inn.readline()
            if line == "":
                print(file=out)
                break
            query = line.strip()
        except KeyboardInterrupt:
            print("\nInterrupted. Bye.", file=out)
            return 0

        if not query:
            continue
        if query.lower() in _EXIT_COMMANDS:
            break

        try:
            answer, sources = await ask_once(
                runner, query, show_sources=show_sources
            )
        except KeyboardInterrupt:
            print("\nInterrupted. Bye.", file=out)
            return 0
        except Exception as exc:  # noqa: BLE001 — CLI 需吞掉并续跑
            print(f"Error: {exc}", file=out)
            if show_trace or show_debug:
                trace = getattr(runner, "last_trace", None)
                if trace is not None:
                    print(file=out)
                    if show_debug:
                        print(
                            format_debug_panel(
                                trace, getattr(runner, "last_result", None)
                            ),
                            file=out,
                        )
                    if show_trace:
                        print(format_trace_summary(trace), file=out)
            print(file=out)
            continue

        print(file=out)
        print("Assistant:", file=out)
        print(answer, file=out)
        if sources is not None:
            print(file=out)
            print(sources, file=out)
        if show_debug:
            trace = getattr(runner, "last_trace", None)
            if trace is not None:
                print(file=out)
                print(
                    format_debug_panel(trace, getattr(runner, "last_result", None)),
                    file=out,
                )
        if show_trace:
            trace = getattr(runner, "last_trace", None)
            if trace is not None:
                print(file=out)
                print(format_trace_summary(trace), file=out)
        print(file=out)

    return 0


async def async_main() -> int:
    config = RagRuntimeConfig.from_env()
    show_debug = parse_show_debug()
    # debug panel 依赖 trace metadata
    if show_debug and not config.trace_enabled:
        config = config.model_copy(update={"trace_enabled": True})
    runner = create_rag_runner(config)
    return await chat_loop(
        runner,
        show_sources=parse_show_sources(),
        show_trace=parse_show_trace() or config.trace_enabled,
        show_debug=show_debug,
    )


def main() -> int:
    try:
        return asyncio.run(async_main())
    except KeyboardInterrupt:
        print("\nInterrupted. Bye.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
