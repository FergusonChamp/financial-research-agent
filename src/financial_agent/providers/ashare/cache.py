"""真实网络响应缓存（非 fixture）。"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_CACHE_DIR = _ROOT / ".cache" / "ashare"


class FileCache:
    """按 key 缓存 JSON / bytes。"""

    def __init__(
        self,
        directory: Path | str = DEFAULT_CACHE_DIR,
        *,
        ttl_seconds: int = 86400,
    ) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.ttl_seconds = ttl_seconds

    def _path(self, namespace: str, key: str, suffix: str) -> Path:
        digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:20]
        safe_ns = "".join(c if c.isalnum() or c in "-_" else "_" for c in namespace)
        return self.directory / safe_ns / f"{digest}{suffix}"

    def get_json(self, namespace: str, key: str) -> Any | None:
        path = self._path(namespace, key, ".json")
        if not path.exists():
            return None
        if self.ttl_seconds > 0 and time.time() - path.stat().st_mtime > self.ttl_seconds:
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return None

    def set_json(self, namespace: str, key: str, value: Any) -> Path:
        path = self._path(namespace, key, ".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def get_bytes(self, namespace: str, key: str) -> bytes | None:
        path = self._path(namespace, key, ".bin")
        if not path.exists():
            return None
        if self.ttl_seconds > 0 and time.time() - path.stat().st_mtime > self.ttl_seconds:
            return None
        return path.read_bytes()

    def set_bytes(self, namespace: str, key: str, value: bytes) -> Path:
        path = self._path(namespace, key, ".bin")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value)
        return path
