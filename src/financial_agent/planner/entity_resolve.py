"""实体解析辅助：代词跟随、公司线索检测。"""

from __future__ import annotations

import re
from typing import Any

_PRONOUN_RE = re.compile(
    r"(它|其|该公司|这家公司|这只股票|该股|标的|上述公司|这家企业)",
)
_TICKER_RE = re.compile(r"(?<!\d)(\d{6})(?!\d)")
_COMPANY_HINT_RE = re.compile(
    r"(茅台|五粮液|宁德时代|比亚迪|招商银行|平安银行|中国平安|美的|"
    r"格力|恒瑞|中芯国际|长江电力|工商银行|建设银行|农业银行|兴业银行|"
    r"泸州老窖|山西汾酒|海尔|格力电器|贵州茅台)"
)


def has_explicit_company_cue(query: str) -> bool:
    """query 是否包含可独立解析的公司线索（代码或公司名关键词）。"""
    q = query or ""
    if _TICKER_RE.search(q):
        return True
    if _COMPANY_HINT_RE.search(q):
        return True
    m = re.search(
        r"(?:分析|研究|看看)\s*([^\s的，,。]{2,20}?)(?:的|未来|最近|投资|公司|$)",
        q,
    )
    if m:
        frag = m.group(1).strip()
        if frag and not _PRONOUN_RE.search(frag) and frag not in {
            "一下",
            "一下这",
            "这家",
            "这个",
        }:
            return True
    return False


def looks_like_pronoun_followup(query: str) -> bool:
    """明显是代词跟随问句，且没有新的公司代码/名称线索。"""
    q = (query or "").strip()
    if not q:
        return False
    if has_explicit_company_cue(q):
        return False
    if _PRONOUN_RE.search(q):
        return True
    if re.match(r"^(进一步|继续|再|另外)?(分析|研究|看看)", q):
        return True
    return False


def seed_entity_usable(entity: dict[str, Any] | None) -> bool:
    if not entity:
        return False
    ticker = str(entity.get("ticker") or "").strip()
    name = str(entity.get("name") or "").strip()
    if not ticker or ticker.lower() in {"none", "null"}:
        return False
    if name in {"未知公司", "None", "null"}:
        return False
    code = ticker.split(".")[0]
    return bool(re.fullmatch(r"\d{6}", code))


def normalize_entity_dict(entity: dict[str, Any]) -> dict[str, Any]:
    out = dict(entity)
    ticker = str(out.get("ticker") or "")
    code = ticker.split(".")[0].zfill(6) if ticker else ""
    if re.fullmatch(r"\d{6}", code):
        out["ticker"] = code
    return out
