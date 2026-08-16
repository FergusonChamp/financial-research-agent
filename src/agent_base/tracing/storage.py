"""Trace 持久化：第一版 JSON 文件。"""

from __future__ import annotations

from pathlib import Path

from agent_base.tracing.models import TraceRecord


class JsonFileTraceStorage:
    """将 TraceRecord 写入 logs/traces/trace_{id}.json。"""

    def __init__(self, directory: str | Path = "logs/traces") -> None:
        self.directory = Path(directory)

    def save(self, trace: TraceRecord) -> Path:
        """落盘并返回文件路径。"""
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"trace_{trace.trace_id}.json"
        path.write_text(
            trace.model_dump_json(indent=2),
            encoding="utf-8",
        )
        return path
