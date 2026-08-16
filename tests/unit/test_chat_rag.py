"""scripts/chat_rag.py 适配器单元测试（不连 Qdrant / LLM）。"""

from __future__ import annotations

import importlib.util
import io
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "chat_rag.py"


def _load_chat_rag():
    """按路径加载 scripts/chat_rag.py（非包模块）。"""
    spec = importlib.util.spec_from_file_location("chat_rag", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # 避免重复执行时污染
    sys.modules["chat_rag"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def chat_rag():
    # 每次重新加载，避免编辑 scripts/chat_rag.py 后仍用旧模块
    return _load_chat_rag()


@pytest.mark.asyncio
async def test_exit_does_not_call_runner(chat_rag) -> None:
    runner = MagicMock()
    runner.run = AsyncMock()
    stdin = io.StringIO("exit\n")
    stdout = io.StringIO()

    code = await chat_rag.chat_loop(runner, stdin=stdin, stdout=stdout)

    assert code == 0
    runner.run.assert_not_called()
    assert "LangGraph RAG Chat" in stdout.getvalue()


@pytest.mark.asyncio
async def test_quit_case_insensitive(chat_rag) -> None:
    runner = MagicMock()
    runner.run = AsyncMock()
    stdin = io.StringIO("QUIT\n")
    stdout = io.StringIO()

    await chat_rag.chat_loop(runner, stdin=stdin, stdout=stdout)
    runner.run.assert_not_called()


@pytest.mark.asyncio
async def test_runner_invocation_and_answer_printing(chat_rag) -> None:
    runner = MagicMock()
    runner.run = AsyncMock(return_value="hello answer")
    stdin = io.StringIO("hello\nquit\n")
    stdout = io.StringIO()

    await chat_rag.chat_loop(runner, show_sources=False, stdin=stdin, stdout=stdout)

    runner.run.assert_awaited_once_with("hello")
    text = stdout.getvalue()
    assert "Assistant:" in text
    assert "hello answer" in text


@pytest.mark.asyncio
async def test_error_continues_loop(chat_rag) -> None:
    runner = MagicMock()
    runner.run = AsyncMock(side_effect=[RuntimeError("boom"), "recovered"])
    stdin = io.StringIO("bad\nok\nquit\n")
    stdout = io.StringIO()

    code = await chat_rag.chat_loop(runner, stdin=stdin, stdout=stdout)

    assert code == 0
    text = stdout.getvalue()
    assert "Error: boom" in text
    assert "recovered" in text
    assert runner.run.await_count == 2


@pytest.mark.asyncio
async def test_show_sources_prints_metadata(chat_rag) -> None:
    chunk = SimpleNamespace(
        chunk_id="c1",
        score=0.91,
        metadata={"source_path": "concepts/a.md", "section_title": "Intro"},
    )
    graph = MagicMock()
    graph.ainvoke = AsyncMock(
        return_value={"answer": "with sources", "retrieved_chunks": [chunk]}
    )
    runner = MagicMock()
    runner._graph = graph
    runner.run = AsyncMock()

    stdin = io.StringIO("q\nexit\n")
    stdout = io.StringIO()
    await chat_rag.chat_loop(runner, show_sources=True, stdin=stdin, stdout=stdout)

    runner.run.assert_not_called()
    graph.ainvoke.assert_awaited_once_with({"query": "q"})
    text = stdout.getvalue()
    assert "with sources" in text
    assert "Sources:" in text
    assert "chunk_id=c1" in text
    assert "source_path=concepts/a.md" in text
    assert "section_title=Intro" in text


def test_parse_show_sources(chat_rag) -> None:
    assert chat_rag.parse_show_sources("true") is True
    assert chat_rag.parse_show_sources("1") is True
    assert chat_rag.parse_show_sources("yes") is True
    assert chat_rag.parse_show_sources("on") is True
    assert chat_rag.parse_show_sources("false") is False
    assert chat_rag.parse_show_sources("") is False
