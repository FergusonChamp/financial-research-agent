"""财务字段解析工具。"""

from __future__ import annotations

import re
from typing import Any


def parse_yi_number(value: Any) -> float | None:
    """解析同花顺式金额：1.47亿 / 1741.44亿 / 数字。"""
    if value is None or value is False:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    text = str(value).strip().replace(",", "")
    if not text or text.lower() in {"false", "none", "nan", "-"}:
        return None
    m = re.match(r"^([+-]?\d+(?:\.\d+)?)(亿|万)?$", text)
    if not m:
        return None
    num = float(m.group(1))
    unit = m.group(2)
    if unit == "亿":
        return num * 100_000_000.0
    if unit == "万":
        return num * 10_000.0
    return num


def parse_float(value: Any) -> float | None:
    if value is None or value is False:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    text = str(value).strip().replace(",", "").replace("%", "")
    if not text or text.lower() in {"false", "none", "nan", "-"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def year_from_period(period: str) -> str | None:
    m = re.search(r"(20\d{2})", str(period or ""))
    return m.group(1) if m else None
