"""三大财务报表 Provider（东方财富 via AkShare）。"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from financial_agent.evidence.facts import FinancialFact, facts_to_metadata
from financial_agent.providers.ashare.cache import FileCache
from financial_agent.providers.ashare.parse_utils import parse_float, year_from_period


def _em_symbol(ticker: str) -> str:
    code = str(ticker).zfill(6)
    if code.startswith(("6", "9")):
        return f"SH{code}"
    if code.startswith(("0", "3")):
        return f"SZ{code}"
    if code.startswith(("4", "8")):
        return f"BJ{code}"
    return f"SH{code}"


def _to_yi(value: Any) -> float | None:
    """东财报表为元，无条件转为亿元。"""
    num = parse_float(value)
    if num is None:
        return None
    return num / 1e8


# 报表行名/列名候选项 → 标准字段（中英兼容东财 long-table）
_INCOME_MAP: list[tuple[str, tuple[str, ...]]] = [
    (
        "revenue",
        (
            "营业总收",
            "营业收入",
            "一、营业总收",
            "TOTAL_OPERATE_INCOME",
            "OPERATE_INCOME",
            "TOTAL_OPERATE_INFLOW",
        ),
    ),
    (
        "gross_profit",
        ("毛利", "营业毛利", "OPERATE_GROSS_PROFIT", "GROSS_PROFIT"),
    ),
    (
        "net_profit",
        (
            "净利润",
            "归属于母公司所有者的净利润",
            "五、净利润",
            "NETPROFIT",
            "PARENT_NETPROFIT",
            "NET_PROFIT",
        ),
    ),
]
_BALANCE_MAP: list[tuple[str, tuple[str, ...]]] = [
    ("total_assets", ("资产总计", "总资", "TOTAL_ASSETS")),
    ("total_liabilities", ("负债合", "负债总计", "TOTAL_LIABILITIES")),
    (
        "equity",
        (
            "股东权益合计",
            "所有者权益合",
            "归属于母公司股东权益合计",
            "TOTAL_EQUITY",
            "TOTAL_PARENT_EQUITY",
            "PARENT_EQUITY",
        ),
    ),
]
_CASH_MAP: list[tuple[str, tuple[str, ...]]] = [
    (
        "operating_cash_flow",
        (
            "经营活动产生的现金流量净",
            "经营活动现金流量净",
            "NETCASH_OPERATE",
            "NET_CASH_OPERATE",
        ),
    ),
    (
        "investing_cash_flow",
        (
            "投资活动产生的现金流量净",
            "投资活动现金流量净",
            "NETCASH_INVEST",
            "NET_CASH_INVEST",
        ),
    ),
]


class AshareStatementsProvider:
    """拉取利润表/资产负债表/现金流量表并标准化为 FinancialFact。"""

    def __init__(self, cache: FileCache | None = None) -> None:
        self.cache = cache or FileCache()
        self.last_warnings: list[str] = []

    def _note(self, tag: str) -> None:
        if tag not in self.last_warnings:
            self.last_warnings.append(tag)

    def _fetch_sheet(self, api_name: str, ticker: str) -> list[dict[str, Any]]:
        key = f"{api_name}_{ticker}"
        cached = self.cache.get_json("statements", key)
        if isinstance(cached, list) and cached:
            return cached
        try:
            import akshare as ak

            fn = getattr(ak, api_name)
            symbol = _em_symbol(ticker)
            df = fn(symbol=symbol)
        except Exception as exc:  # noqa: BLE001
            self._note(f"statements_fetch_failed:{api_name}:{type(exc).__name__}")
            return []
        if df is None or getattr(df, "empty", True):
            self._note(f"statements_empty:{api_name}")
            return []
        rows = df.to_dict(orient="records")
        self.cache.set_json("statements", key, rows)
        return rows

    def _extract_period_columns(self, rows: list[dict[str, Any]]) -> list[str]:
        if not rows:
            return []
        sample = rows[0]
        periods: list[str] = []
        for k in sample.keys():
            ks = str(k)
            if re_year := year_from_period(ks):
                if "12-31" in ks or ks.endswith(re_year) or len(ks) >= 8:
                    periods.append(ks)
        # 东财常见：REPORT_DATE 列 + 各期列；或第一列为项目名
        if not periods:
            for k in sample.keys():
                if str(k) not in {"SECURITY_CODE", "SECURITY_NAME_ABBR", "REPORT_DATE", "OPTION_TYPE", "ITEM"}:
                    if year_from_period(str(k)):
                        periods.append(str(k))
        return sorted(set(periods))

    def _lookup_row_value(
        self,
        rows: list[dict[str, Any]],
        aliases: tuple[str, ...],
        period_col: str,
    ) -> float | None:
        name_keys = ("ITEM", "item", "指标", "项目", "SECURITY_NAME_ABBR")
        for row in rows:
            name = None
            for nk in name_keys:
                if nk in row and row[nk] is not None:
                    name = str(row[nk]).strip()
                    break
            # 宽表：REPORT_DATE 为行
            if name is None and "REPORT_DATE" in row:
                continue
            if name is None:
                # 尝试任意字符串列
                for v in row.values():
                    if isinstance(v, str) and any(a in v for a in aliases):
                        name = v
                        break
            if not name:
                continue
            if any(a in name for a in aliases):
                return _to_yi(row.get(period_col))
        # 长表格式：每行一个 REPORT_DATE
        for row in rows:
            rd = str(row.get("REPORT_DATE") or row.get("报告期") or "")
            if period_col not in rd and year_from_period(period_col) not in rd:
                if rd != period_col:
                    continue
            for a in aliases:
                for k, v in row.items():
                    if a in str(k) or (isinstance(v, str) and a in v):
                        pass
            for a in aliases:
                if a in row:
                    return _to_yi(row.get(a))
        return None

    def _facts_from_long_table(
        self,
        *,
        rows: list[dict[str, Any]],
        field_map: list[tuple[str, tuple[str, ...]]],
        statement: str,
        ticker: str,
        company: str,
        start_year: int,
        end_year: int,
    ) -> list[FinancialFact]:
        """东财长表：每行一个报告期，列为科目。"""
        facts: list[FinancialFact] = []
        fetched = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        for row in rows:
            period = str(row.get("REPORT_DATE") or row.get("报告期") or "")
            year = year_from_period(period)
            if not year:
                continue
            if not (period.endswith("12-31") or period.endswith(f"{year}-12-31") or len(period) == 4):
                # 允许纯年份或年报
                if "12-31" not in period and len(period) > 4:
                    continue
            y = int(year)
            if y < start_year or y > end_year:
                continue
            for field, aliases in field_map:
                val = None
                # 精确列名（含英文）优先，再做大小写不敏感匹配
                lower_map = {str(k).upper(): k for k in row.keys()}
                for a in aliases:
                    if a in row:
                        val = _to_yi(row.get(a))
                        if val is not None:
                            break
                    key = lower_map.get(str(a).upper())
                    if key is not None:
                        val = _to_yi(row.get(key))
                        if val is not None:
                            break
                if val is None:
                    continue
                facts.append(
                    FinancialFact(
                        id=f"fact_{ticker}_{statement}_{field}_{year}_{uuid4().hex[:6]}",
                        ticker=ticker,
                        company=company,
                        statement=statement,  # type: ignore[arg-type]
                        field=field,
                        period=year,
                        value=val,
                        unit="亿元",
                        provider="akshare_em",
                        as_of=fetched,
                    )
                )
        return facts

    def load_facts(
        self,
        *,
        ticker: str,
        company: str,
        start_year: int = 2021,
        end_year: int | None = None,
    ) -> list[FinancialFact]:
        self.last_warnings = []
        end_year = end_year or datetime.now().year
        facts: list[FinancialFact] = []
        sheets = (
            ("stock_profit_sheet_by_report_em", "income", _INCOME_MAP),
            ("stock_balance_sheet_by_report_em", "balance", _BALANCE_MAP),
            ("stock_cash_flow_sheet_by_report_em", "cash_flow", _CASH_MAP),
        )
        for api, statement, fmap in sheets:
            rows = self._fetch_sheet(api, ticker)
            if not rows:
                continue
            # 优先长表
            if any("REPORT_DATE" in r or "报告期" in r for r in rows[:3]):
                facts.extend(
                    self._facts_from_long_table(
                        rows=rows,
                        field_map=fmap,
                        statement=statement,
                        ticker=ticker,
                        company=company,
                        start_year=start_year,
                        end_year=end_year,
                    )
                )
                continue
            # 宽表：行=科目，列=期间
            periods = self._extract_period_columns(rows)
            for period_col in periods:
                year = year_from_period(period_col)
                if not year:
                    continue
                y = int(year)
                if y < start_year or y > end_year:
                    continue
                if "12-31" not in str(period_col) and str(period_col) != year:
                    continue
                for field, aliases in fmap:
                    val = self._lookup_row_value(rows, aliases, period_col)
                    if val is None:
                        continue
                    facts.append(
                        FinancialFact(
                            id=f"fact_{ticker}_{statement}_{field}_{year}_{uuid4().hex[:6]}",
                            ticker=ticker,
                            company=company,
                            statement=statement,  # type: ignore[arg-type]
                            field=field,
                            period=year,
                            value=val,
                            unit="亿元",
                            provider="akshare_em",
                        )
                    )
        return facts

    def merge_into_annual_metadata(
        self,
        *,
        ticker: str,
        company: str,
        annual_meta_by_year: dict[str, dict[str, Any]],
        start_year: int = 2021,
        end_year: int | None = None,
    ) -> dict[str, dict[str, Any]]:
        """将三表事实并入按年 metadata（不覆盖已有非空摘要字段）。"""
        facts = self.load_facts(
            ticker=ticker,
            company=company,
            start_year=start_year,
            end_year=end_year,
        )
        by_year: dict[str, list[FinancialFact]] = {}
        for f in facts:
            by_year.setdefault(f.period, []).append(f)
        out = {k: dict(v) for k, v in annual_meta_by_year.items()}
        for year, flist in by_year.items():
            meta = out.setdefault(year, {})
            patch = facts_to_metadata(flist)
            for k, v in patch.items():
                if meta.get(k) is None and v is not None:
                    meta[k] = v
            meta.setdefault("facts", [])
            if isinstance(meta["facts"], list):
                meta["facts"].extend([f.model_dump() for f in flist])
            meta["has_statements"] = True
        return out
