"""A 股财务与行情 Evidence Provider。"""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any
from uuid import uuid4

from financial_agent.evidence.schemas import Evidence
from financial_agent.providers.ashare.cache import FileCache
from financial_agent.providers.ashare.errors import ProviderUnavailableError
from financial_agent.providers.ashare.parse_utils import (
    parse_float,
    parse_yi_number,
    year_from_period,
)
from financial_agent.providers.ashare.statements_provider import AshareStatementsProvider


def _parse_ratio_percent(raw: Any) -> float | None:
    """解析毛利率/ROE 等：45.2 / '45.2%' → 0.452；已是小数则保持。"""
    num = parse_float(raw)
    if num is None:
        return None
    if abs(num) > 1.0:
        return num / 100.0
    return num


def _to_yi_amount(raw: Any) -> float | None:
    """同花顺金额统一转为亿元。

    parse_yi_number 返回「元」，此处统一 /1e8 归一到亿元，
    与 statements_provider（东财）的量纲保持一致。
    """
    num = parse_yi_number(raw)
    if num is None:
        return None
    return num / 1e8


class AshareFinancialProvider:
    SOURCE = "akshare://stock_financial_abstract_ths"
    PRICE_SOURCE = "akshare://stock_zh_a_hist"

    def __init__(
        self,
        cache: FileCache | None = None,
        statements: AshareStatementsProvider | None = None,
    ) -> None:
        self.cache = cache or FileCache()
        self.statements = statements or AshareStatementsProvider(cache=self.cache)

    def _fetch_abstract_rows(self, ticker: str) -> list[dict[str, Any]]:
        key = f"abstract_ths_{ticker}"
        cached = self.cache.get_json("financial", key)
        if isinstance(cached, list) and cached:
            return cached
        try:
            import akshare as ak

            frame = ak.stock_financial_abstract_ths(
                symbol=ticker, indicator="按报告期"
            )
        except Exception as exc:  # noqa: BLE001
            raise ProviderUnavailableError(f"财务摘要获取失败: {ticker}: {exc}") from exc
        rows = frame.to_dict(orient="records")
        self.cache.set_json("financial", key, rows)
        return rows

    def _fetch_latest_price(
        self, ticker: str
    ) -> tuple[float | None, str | None, list[str]]:
        """返回 (price, as_of, warnings)。多路径兜底，失败写显式 warning。"""
        warnings: list[str] = []
        end = date.today()
        start = end.replace(year=end.year - 1)
        key = f"price_{ticker}_{start.isoformat()}_{end.isoformat()}"
        cached = self.cache.get_json("financial", key)
        if isinstance(cached, dict) and cached.get("price") is not None:
            return float(cached["price"]), cached.get("as_of"), warnings

        code = str(ticker).zfill(6)
        try:
            import akshare as ak
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"price_fetch_failed:akshare_import:{exc}")
            return None, None, warnings

        # 1) 日线历史收盘价
        try:
            frame = ak.stock_zh_a_hist(
                symbol=code,
                period="daily",
                start_date=start.strftime("%Y%m%d"),
                end_date=end.strftime("%Y%m%d"),
                adjust="",
            )
            if frame is not None and not frame.empty:
                last = frame.iloc[-1]
                price, as_of = float(last["收盘"]), str(last["日期"])
                self.cache.set_json(
                    "financial", key, {"price": price, "as_of": as_of, "via": "hist"}
                )
                return price, as_of, warnings
            warnings.append("price_fetch_failed:hist_empty")
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"price_fetch_failed:hist:{exc}")

        # 2) 东财实时行情
        try:
            spot = ak.stock_zh_a_spot_em()
            if spot is not None and not spot.empty:
                col_code = "代码" if "代码" in spot.columns else None
                col_price = "最新价" if "最新价" in spot.columns else None
                if col_code and col_price:
                    hit = spot[spot[col_code].astype(str).str.zfill(6) == code]
                    if not hit.empty:
                        price = float(hit.iloc[0][col_price])
                        as_of = date.today().isoformat()
                        self.cache.set_json(
                            "financial",
                            key,
                            {"price": price, "as_of": as_of, "via": "spot_em"},
                        )
                        return price, as_of, warnings
            warnings.append("price_fetch_failed:spot_em_miss")
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"price_fetch_failed:spot_em:{exc}")

        # 3) 个股信息
        try:
            info = ak.stock_individual_info_em(symbol=code)
            if info is not None and not info.empty:
                # 常见列：item/value 或 指标/值
                cols = {str(c): c for c in info.columns}
                item_col = cols.get("item") or cols.get("指标")
                val_col = cols.get("value") or cols.get("值")
                if item_col is not None and val_col is not None:
                    for _, row in info.iterrows():
                        label = str(row[item_col])
                        if "最新价" in label or label in {"现价", "价格"}:
                            price = parse_float(row[val_col])
                            if price is not None:
                                as_of = date.today().isoformat()
                                self.cache.set_json(
                                    "financial",
                                    key,
                                    {
                                        "price": price,
                                        "as_of": as_of,
                                        "via": "individual_info",
                                    },
                                )
                                return price, as_of, warnings
            warnings.append("price_fetch_failed:individual_info_miss")
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"price_fetch_failed:individual_info:{exc}")

        # 4) Tushare Pro 日线兜底（需 TUSHARE_TOKEN + tushare 包）
        try:
            from financial_agent.providers.tushare.client import TushareClient

            ts_price, ts_as_of, ts_warn = TushareClient().fetch_latest_close(code)
            warnings.extend(ts_warn)
            if ts_price is not None:
                as_of = ts_as_of or date.today().isoformat()
                self.cache.set_json(
                    "financial",
                    key,
                    {"price": ts_price, "as_of": as_of, "via": "tushare"},
                )
                return ts_price, as_of, warnings
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"price_fetch_failed:tushare:{exc}")

        warnings.append("price_fetch_failed:all_paths")
        return None, None, warnings

    def annual_financial_evidence(
        self,
        *,
        ticker: str,
        company: str,
        start_year: int | None = None,
        end_year: int | None = None,
    ) -> list[Evidence]:
        start_year = start_year or 2021
        end_year = end_year or date.today().year
        annual_by_year: dict[str, dict[str, Any]] = {}
        for row in self._fetch_abstract_rows(ticker):
            period = str(row.get("报告期") or "")
            year = year_from_period(period)
            if (
                not year
                or not period.endswith("12-31")
                or not start_year <= int(year) <= end_year
            ):
                continue
            revenue = _to_yi_amount(row.get("营业总收入"))
            net_profit = _to_yi_amount(row.get("净利润"))
            if revenue is None and net_profit is None:
                continue
            annual_by_year[year] = {
                "date": period,
                "revenue": revenue,
                "net_profit": net_profit,
                "eps": parse_float(row.get("基本每股收益")),
                "book_value_per_share": parse_float(row.get("每股净资产")),
                "gross_profit": _to_yi_amount(
                    row.get("毛利润") or row.get("销售毛利")
                ),
                "equity": _to_yi_amount(row.get("股东权益") or row.get("净资产")),
                "total_assets": _to_yi_amount(
                    row.get("总资产") or row.get("资产总计")
                ),
                "total_liabilities": _to_yi_amount(
                    row.get("总负债") or row.get("负债合计")
                ),
                "operating_cash_flow": _to_yi_amount(
                    row.get("经营现金流量净额")
                    or row.get("经营活动产生的现金流量净额")
                ),
                # THS 直接给出的比率（入库为小数，如 0.452）
                "gross_margin": _parse_ratio_percent(row.get("销售毛利率")),
                "net_margin": _parse_ratio_percent(row.get("销售净利率")),
                "roe": _parse_ratio_percent(
                    row.get("净资产收益率")
                    or row.get("净资产收益率-摊薄")
                    or row.get("净资产收益率_摊薄")
                ),
            }
        merge_warnings: list[str] = []
        try:
            annual_by_year = self.statements.merge_into_annual_metadata(
                ticker=ticker,
                company=company,
                annual_meta_by_year=annual_by_year,
                start_year=start_year,
                end_year=end_year,
            )
            for tag in getattr(self.statements, "last_warnings", []) or []:
                if tag not in merge_warnings:
                    merge_warnings.append(tag)
        except Exception as exc:  # noqa: BLE001
            merge_warnings.append(f"statements_merge_failed:{exc}")

        fetched_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        evidence: list[Evidence] = []
        for year in sorted(annual_by_year):
            metadata = annual_by_year[year]
            if metadata.get("revenue") is None and metadata.get("net_profit") is None:
                continue
            labels = (
                ("revenue", "营业总收入", "亿元", 2),
                ("gross_profit", "毛利润", "亿元", 2),
                ("net_profit", "归属于上市公司股东的净利润", "亿元", 2),
                ("equity", "股东权益", "亿元", 2),
                ("total_assets", "总资产", "亿元", 2),
                ("total_liabilities", "总负债", "亿元", 2),
                ("operating_cash_flow", "经营现金流净额", "亿元", 2),
                ("investing_cash_flow", "投资现金流净额", "亿元", 2),
                ("eps", "每股收益EPS", "元", 4),
                ("book_value_per_share", "每股净资产BPS", "元", 4),
                ("gross_margin", "销售毛利率", "", 4),
                ("net_margin", "销售净利率", "", 4),
                ("roe", "净资产收益率ROE", "", 4),
            )
            parts = []
            for key, label, unit, digits in labels:
                if metadata.get(key) is not None:
                    prefix = f"{year}年公司实现" if key == "revenue" else ""
                    val = float(metadata[key])
                    if key in {"gross_margin", "net_margin", "roe"}:
                        parts.append(f"{prefix}{label}{val * 100:.{max(digits - 2, 1)}f}%")
                    else:
                        parts.append(
                            f"{prefix}{label}{val:.{digits}f}{unit}"
                        )
            meta_out = {
                "company": company,
                "ticker": ticker,
                "document_type": "annual_report",
                "provider": "akshare",
                "url": (
                    "https://basic.10jqka.com.cn/basicapi/finance/"
                    f"index/?code={ticker}"
                ),
                "fetched_at": fetched_at,
                **{
                    key: metadata.get(key)
                    for key in (
                        "revenue",
                        "net_profit",
                        "gross_profit",
                        "equity",
                        "total_assets",
                        "total_liabilities",
                        "operating_cash_flow",
                        "investing_cash_flow",
                        "eps",
                        "book_value_per_share",
                        "gross_margin",
                        "net_margin",
                        "roe",
                        "has_statements",
                        "facts",
                    )
                },
            }
            if merge_warnings:
                meta_out["pack_degradation"] = list(merge_warnings)
            evidence.append(
                Evidence(
                    id=f"ashare_fin_{ticker}_{year}_{uuid4().hex[:6]}",
                    source=self.SOURCE,
                    document=f"{company}{year}年度财务摘要",
                    date=str(metadata.get("date") or year),
                    period=year,
                    content="；".join(parts) + "。",
                    metadata=meta_out,
                    score=1.0,
                )
            )
        evidence.sort(key=lambda item: str(item.period or ""))
        return evidence

    def market_snapshot_evidence(
        self,
        *,
        ticker: str,
        company: str,
        annual_evidence: list[Evidence] | None = None,
    ) -> Evidence | None:
        price, as_of, price_warnings = self._fetch_latest_price(ticker)
        if price is None:
            return None
        # 缓存 via 标记（用于 provider/source）
        end = date.today()
        start = end.replace(year=end.year - 1)
        cache_key = f"price_{ticker}_{start.isoformat()}_{end.isoformat()}"
        cached = self.cache.get_json("financial", cache_key)
        via = str((cached or {}).get("via") or "akshare") if isinstance(cached, dict) else "akshare"

        # Tushare daily_basic：优先写入官方 pe_ttm / pb
        ts_pe = ts_pb = None
        try:
            from financial_agent.providers.tushare.client import TushareClient

            basic, ts_warn = TushareClient().fetch_daily_basic(ticker)
            price_warnings = list(price_warnings or []) + list(ts_warn)
            if basic:
                if basic.get("pe_ttm") is not None:
                    ts_pe = float(basic["pe_ttm"])
                if basic.get("pb") is not None:
                    ts_pb = float(basic["pb"])
                if not as_of and basic.get("as_of"):
                    as_of = str(basic["as_of"])
        except Exception as exc:  # noqa: BLE001
            price_warnings = list(price_warnings or []) + [f"tushare_daily_basic:{exc}"]

        eps = bps = None
        for item in reversed(annual_evidence or []):
            metadata = item.metadata or {}
            eps = eps if eps is not None else metadata.get("eps")
            bps = bps if bps is not None else metadata.get("book_value_per_share")
            if eps is not None and bps is not None:
                break
        parts = [f"市场快照：股价：{price:.2f}元"]
        if eps is not None:
            parts.append(f"每股收益EPS：{float(eps):.4f}元")
        if bps is not None:
            parts.append(f"每股净资产BPS：{float(bps):.4f}元")
        pe_val = ts_pe
        pb_val = ts_pb
        if pe_val is None and eps not in (None, 0) and float(eps) != 0:
            pe_val = float(price) / float(eps)
            parts.append(f"粗算PE：{pe_val:.2f}x")
        elif pe_val is not None:
            parts.append(f"PE(TTM)：{pe_val:.2f}x")
        if pb_val is None and bps not in (None, 0) and float(bps) != 0:
            pb_val = float(price) / float(bps)
            parts.append(f"粗算PB：{pb_val:.2f}x")
        elif pb_val is not None:
            parts.append(f"PB：{pb_val:.2f}x")
        parts.append("同业PE不可用；同业PB不可用")
        provider = "tushare" if via == "tushare" or ts_pe is not None or ts_pb is not None else "akshare"
        source = (
            "tushare://daily_basic"
            if provider == "tushare"
            else self.PRICE_SOURCE
        )
        return Evidence(
            id=f"ashare_mkt_{ticker}_{uuid4().hex[:6]}",
            source=source,
            document=f"{company}市场估值快照",
            date=as_of,
            period=year_from_period(as_of or "") or str(date.today().year),
            content="；".join(parts) + "。",
            metadata={
                "company": company,
                "ticker": ticker,
                "document_type": "announcement",
                "provider": provider,
                "url": f"https://quote.eastmoney.com/{ticker}.html",
                "fetched_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                "price": price,
                "eps": eps,
                "book_value_per_share": bps,
                "pe": pe_val,
                "pb": pb_val,
                "peer_pe": None,
                "peer_pb": None,
                "price_via": via,
                "price_fetch_warnings": price_warnings or None,
            },
            score=0.95,
        )

    def peer_valuation_evidence(
        self,
        *,
        ticker: str,
        company: str,
        annual_evidence: list[Evidence] | None = None,
    ) -> Evidence | None:
        from financial_agent.providers.ashare.peers import peers_for

        peers = peers_for(ticker)
        if not peers:
            return None
        pe_values: list[float] = []
        pb_values: list[float] = []
        descriptions: list[str] = []
        for peer_code, peer_name in peers[:4]:
            try:
                price, _, _ = self._fetch_latest_price(peer_code)
                rows = self._fetch_abstract_rows(peer_code)
            except Exception:  # noqa: BLE001
                continue
            eps = bps = None
            for row in reversed(rows):
                if not str(row.get("报告期") or "").endswith("12-31"):
                    continue
                eps = parse_float(row.get("基本每股收益"))
                bps = parse_float(row.get("每股净资产"))
                if eps is not None:
                    break
            if price is None or not eps:
                continue
            pe = price / eps
            pe_values.append(pe)
            description = f"{peer_name}({peer_code}) PE={pe:.1f}x"
            if bps:
                pb = price / bps
                pb_values.append(pb)
                description += f" PB={pb:.1f}x"
            descriptions.append(description)
        if not pe_values:
            return None
        peer_pe = sorted(pe_values)[len(pe_values) // 2]
        peer_pb = sorted(pb_values)[len(pb_values) // 2] if pb_values else None
        price_self, as_of, _ = self._fetch_latest_price(ticker)
        historical_pe = [
            float(price_self) / float(eps)
            for item in annual_evidence or []
            if price_self and (eps := (item.metadata or {}).get("eps"))
        ]
        latest_eps = next(
            (
                float((item.metadata or {})["eps"])
                for item in reversed(annual_evidence or [])
                if (item.metadata or {}).get("eps") is not None
            ),
            None,
        )
        current_pe = price_self / latest_eps if price_self and latest_eps else None
        percentile = (
            sum(value <= current_pe for value in historical_pe) / len(historical_pe)
            if current_pe is not None and historical_pe
            else None
        )
        parts = [
            f"同业估值比较（可审计集合）：{'; '.join(descriptions)}",
            f"同业PE中位数={peer_pe:.1f}x",
        ]
        if peer_pb is not None:
            parts.append(f"同业PB中位数={peer_pb:.1f}x")
        if current_pe is not None:
            parts.append(f"本公司粗算PE={current_pe:.1f}x（现价/最新年报EPS）")
        if percentile is not None:
            parts.append(
                f"相对历史粗算PE分位={percentile * 100:.0f}%（样本n={len(historical_pe)}）"
            )
        return Evidence(
            id=f"ashare_peer_{ticker}_{uuid4().hex[:6]}",
            source="akshare://peer_universe",
            document=f"{company}同业估值比较",
            date=as_of,
            period=str(date.today().year),
            content="；".join(parts) + "。",
            metadata={
                "company": company,
                "ticker": ticker,
                "document_type": "research",
                "provider": "akshare",
                "fetched_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                "peer_pe": peer_pe,
                "peer_pb": peer_pb,
                "pe": current_pe,
                "pe_percentile": percentile,
                "peers": [{"ticker": code, "name": name} for code, name in peers],
                "url": f"https://quote.eastmoney.com/{ticker}.html",
            },
            score=0.92,
        )

    def build_evidence_pack(
        self,
        *,
        ticker: str,
        company: str,
        start_year: int | None = None,
        end_year: int | None = None,
    ) -> list[Evidence]:
        annuals = self.annual_financial_evidence(
            ticker=ticker,
            company=company,
            start_year=start_year,
            end_year=end_year,
        )
        out = list(annuals)
        try:
            market = self.market_snapshot_evidence(
                ticker=ticker, company=company, annual_evidence=annuals
            )
        except Exception:  # noqa: BLE001
            market = None
        if market is not None:
            out.append(market)
        try:
            peer = self.peer_valuation_evidence(
                ticker=ticker, company=company, annual_evidence=annuals
            )
        except Exception:  # noqa: BLE001
            peer = None
        if peer is not None:
            if market is not None:
                for key in ("peer_pe", "peer_pb", "pe_percentile"):
                    market.metadata[key] = peer.metadata.get(key)
                if peer.metadata.get("pe") is not None:
                    market.content = (
                        (market.content or "").rstrip("。")
                        + f"；同业PE：{peer.metadata.get('peer_pe')}；"
                        f"同业PB：{peer.metadata.get('peer_pb')}；"
                        f"历史PE分位：{peer.metadata.get('pe_percentile')}。"
                    )
            out.append(peer)
        if not out:
            raise ProviderUnavailableError(f"未获取到财务/行情 Evidence: {ticker}")
        return out
