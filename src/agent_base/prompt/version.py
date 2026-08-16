"""提示词版本模型。"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from agent_base.prompt.template import PromptTemplate


@dataclass
class PromptVersion:
    """同一 prompt id 下的一个版本快照。"""

    version: str
    template: PromptTemplate
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    metadata: dict[str, Any] = field(default_factory=dict)
