"""会话数据模型。"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4


@dataclass
class Session:
    """会话元数据，可与 RunContext.session_id 对齐。"""

    id: str = field(default_factory=lambda: str(uuid4()))
    tenant_id: str = "default"
    user_id: str = "anonymous"
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))
