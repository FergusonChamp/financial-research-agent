"""A 股实体解析：AkShare 代码/名称清单。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from financial_agent.providers.ashare.cache import FileCache
from financial_agent.providers.ashare.errors import (
    EntityNotFoundError,
    ProviderUnavailableError,
)


@dataclass(frozen=True)
class ResolvedEntity:
    name: str
    ticker: str
    exchange: str
    industry: str | None = None
    aliases: list[str] | None = None

    @property
    def symbol(self) -> str:
        return f"{self.ticker}.{self.exchange}"


def _exchange_for_code(code: str) -> str:
    if code.startswith(("6", "9")):
        return "SH"
    if code.startswith(("0", "3")):
        return "SZ"
    if code.startswith(("4", "8")):
        return "BJ"
    return "SH"


class AshareEntityProvider:
    """通过 AkShare `stock_info_a_code_name` 解析 A 股实体。"""

    def __init__(self, cache: FileCache | None = None) -> None:
        self.cache = cache or FileCache()
        self._by_code: dict[str, str] = {}
        self._by_name: dict[str, str] = {}
        self._loaded = False

    def _load(self) -> None:
        if self._loaded:
            return
        cached = self.cache.get_json("entity", "stock_info_a_code_name_v1")
        rows: list[dict[str, Any]]
        if isinstance(cached, list) and cached:
            rows = cached
        else:
            try:
                import akshare as ak

                df = ak.stock_info_a_code_name()
            except Exception as exc:  # noqa: BLE001
                raise ProviderUnavailableError(f"无法加载 A 股清单: {exc}") from exc
            rows = [
                {"code": str(r["code"]).zfill(6), "name": str(r["name"]).strip()}
                for _, r in df.iterrows()
            ]
            self.cache.set_json("entity", "stock_info_a_code_name_v1", rows)
        self._by_code = {r["code"]: r["name"] for r in rows}
        self._by_name = {r["name"]: r["code"] for r in rows}
        for name, code in list(self._by_name.items()):
            for suffix in ("股份", "集团", "有限公司", "公司"):
                short = name.replace(suffix, "")
                if short and short not in self._by_name:
                    self._by_name[short] = code
        self._loaded = True

    def _entity_from_code(self, code: str, *, alias: str | None = None) -> ResolvedEntity:
        name = self._by_code[code]
        aliases = [code, name]
        if alias and alias not in aliases:
            aliases.insert(0, alias)
        return ResolvedEntity(
            name=name,
            ticker=code,
            exchange=_exchange_for_code(code),
            industry=self._lookup_industry(code),
            aliases=aliases,
        )

    def resolve_all(self, query: str) -> list[ResolvedEntity]:
        """解析查询中出现的全部 A 股实体（按首次出现顺序，代码优先去重）。"""
        self._load()
        text = (query or "").strip()
        if not text:
            raise EntityNotFoundError("查询为空，无法解析公司实体")

        found: list[tuple[int, ResolvedEntity]] = []
        seen_codes: set[str] = set()

        for m in re.finditer(r"(?<!\d)(\d{6})(?!\d)", text):
            code = m.group(1)
            if code in seen_codes or code not in self._by_code:
                continue
            seen_codes.add(code)
            found.append((m.start(), self._entity_from_code(code)))

        name_hits: list[tuple[str, int, int]] = []
        for name in self._by_name:
            if not name or name not in text:
                continue
            start = 0
            while True:
                idx = text.find(name, start)
                if idx < 0:
                    break
                name_hits.append((name, idx, idx + len(name)))
                start = idx + 1
        name_hits.sort(key=lambda x: (-(x[2] - x[1]), x[1]))
        occupied: list[tuple[int, int]] = []
        for name, start, end in name_hits:
            if any(not (end <= a or start >= b) for a, b in occupied):
                continue
            code = self._by_name[name]
            if code in seen_codes:
                continue
            seen_codes.add(code)
            occupied.append((start, end))
            found.append((start, self._entity_from_code(code, alias=name)))

        if found:
            found.sort(key=lambda x: x[0])
            return [ent for _, ent in found]
        raise EntityNotFoundError(f"未在 A 股上市公司中找到实体: {text}")

    def resolve(self, query: str) -> ResolvedEntity:
        self._load()
        text = (query or "").strip()
        if not text:
            raise EntityNotFoundError("查询为空，无法解析公司实体")

        try:
            multi = self.resolve_all(text)
            if multi:
                return multi[0]
        except EntityNotFoundError:
            pass

        m_code = re.search(r"(?<!\d)(\d{6})(?!\d)", text)
        if m_code:
            code = m_code.group(1)
            name = self._by_code.get(code)
            if not name:
                raise EntityNotFoundError(f"未找到 A 股代码: {code}")
            return ResolvedEntity(
                name=name,
                ticker=code,
                exchange=_exchange_for_code(code),
                industry=self._lookup_industry(code),
                aliases=[code, name],
            )

        candidates = [n for n in self._by_name if n and n in text]
        if candidates:
            name = max(candidates, key=len)
            code = self._by_name[name]
            return ResolvedEntity(
                name=self._by_code[code],
                ticker=code,
                exchange=_exchange_for_code(code),
                industry=self._lookup_industry(code),
                aliases=[name, code],
            )

        m = re.search(
            r"(?:分析|研究|看看)?(.{2,20}?)(?:的|未来|最近|投资|成长|价值|年|公司|$)",
            text,
        )
        fragment = (m.group(1) if m else "").strip(" 《》\"'，。！？")
        fragment = re.sub(r"20\d{2}.*$", "", fragment).strip()
        if fragment in {
            "它",
            "其",
            "该公司",
            "这家公司",
            "这只股票",
            "该股",
            "标的",
            "进一步分析它",
            "它的毛利率如何",
        } or re.fullmatch(r"[它其该这]+.*", fragment or ""):
            raise EntityNotFoundError(f"未在 A 股上市公司中找到实体: {fragment or text}")
        if fragment in self._by_name:
            code = self._by_name[fragment]
            return ResolvedEntity(
                name=self._by_code[code],
                ticker=code,
                exchange=_exchange_for_code(code),
                industry=self._lookup_industry(code),
                aliases=[fragment, code],
            )
        if fragment and len(fragment) >= 3:
            fuzzy = [
                n
                for n in self._by_name
                if fragment in n or (len(n) >= 3 and n in fragment)
            ]
            contains = [n for n in fuzzy if fragment in n]
            pool = contains or fuzzy
            if len(pool) == 1:
                name = pool[0]
                code = self._by_name[name]
                return ResolvedEntity(
                    name=self._by_code[code],
                    ticker=code,
                    exchange=_exchange_for_code(code),
                    industry=self._lookup_industry(code),
                    aliases=[fragment, name, code],
                )
            if len(pool) > 1:
                exact = [n for n in pool if n == fragment]
                if exact:
                    name = exact[0]
                else:
                    name = max(pool, key=len)
                    top = sorted(pool, key=len, reverse=True)
                    if len(top) >= 2 and len(top[0]) - len(top[1]) < 2:
                        raise EntityNotFoundError(
                            f"实体解析歧义，请指定公司全名或代码: {fragment}"
                        )
                code = self._by_name[name]
                return ResolvedEntity(
                    name=self._by_code[code],
                    ticker=code,
                    exchange=_exchange_for_code(code),
                    industry=self._lookup_industry(code),
                    aliases=[fragment, name, code],
                )

        raise EntityNotFoundError(f"未在 A 股上市公司中找到实体: {fragment or text}")

    def _lookup_industry(self, ticker: str) -> str | None:
        """尽力查询行业；失败返回 None。"""
        key = f"industry_{ticker}"
        cached = self.cache.get_json("entity", key)
        if isinstance(cached, dict) and cached.get("industry"):
            return str(cached["industry"])
        try:
            import akshare as ak

            df = ak.stock_individual_info_em(symbol=ticker)
            if df is None or df.empty:
                return None
            industry = None
            for _, row in df.iterrows():
                item = str(row.get("item") or (row.iloc[0] if len(row) else ""))
                val = (
                    row.get("value")
                    if "value" in getattr(row, "index", [])
                    else (row.iloc[1] if len(row) > 1 else None)
                )
                if "行业" in item and val is not None:
                    industry = str(val).strip()
                    break
            if industry:
                self.cache.set_json("entity", key, {"industry": industry})
            return industry
        except Exception:  # noqa: BLE001
            return None
