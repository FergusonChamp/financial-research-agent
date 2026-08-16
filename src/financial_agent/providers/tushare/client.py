"""Tushare Pro 客户端：最新收盘价与 daily_basic 估值。"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

from financial_agent.providers.keys import resolve_tushare_token


def to_ts_code(ticker: str) -> str:
    """6 位 A 股代码 → Tushare ts_code。"""
    code = str(ticker or "").strip().zfill(6)
    if "." in str(ticker or ""):
        return str(ticker).strip().upper()
    if code.startswith(("6", "9")):
        return f"{code}.SH"
    if code.startswith(("0", "3")):
        return f"{code}.SZ"
    if code.startswith(("4", "8")):
        return f"{code}.BJ"
    return f"{code}.SH"


class TushareClient:
    """懒加载 pro_api；无 Token / 未安装包时方法返回 None + warnings。"""

    def __init__(self, token: str | None = None) -> None:
        self.token = resolve_tushare_token(token)
        self._pro: Any | None = None

    def _api(self) -> Any | None:
        if not self.token:
            return None
        if self._pro is not None:
            return self._pro
        try:
            import tushare as ts
        except Exception:  # noqa: BLE001
            return None
        self._pro = ts.pro_api(self.token)
        return self._pro

    def fetch_latest_close(
        self, ticker: str
    ) -> tuple[float | None, str | None, list[str]]:
        """近约 20 日日线取最新 close。返回 (price, as_of YYYY-MM-DD, warnings)。"""
        warnings: list[str] = []
        pro = self._api()
        if pro is None:
            if not self.token:
                warnings.append("tushare_skip:missing_token")
            else:
                warnings.append("tushare_skip:import_failed")
            return None, None, warnings
        ts_code = to_ts_code(ticker)
        end = date.today()
        start = end - timedelta(days=30)
        try:
            frame = pro.daily(
                ts_code=ts_code,
                start_date=start.strftime("%Y%m%d"),
                end_date=end.strftime("%Y%m%d"),
            )
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"tushare_daily_failed:{exc}")
            return None, None, warnings
        if frame is None or getattr(frame, "empty", True):
            warnings.append("tushare_daily_empty")
            return None, None, warnings
        # 按交易日升序后取最后一行
        try:
            if "trade_date" in frame.columns:
                frame = frame.sort_values("trade_date")
            last = frame.iloc[-1]
            price = float(last["close"])
            raw_date = str(last.get("trade_date") or "")
            as_of = (
                f"{raw_date[:4]}-{raw_date[4:6]}-{raw_date[6:8]}"
                if len(raw_date) == 8
                else raw_date
            )
            return price, as_of, warnings
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"tushare_daily_parse:{exc}")
            return None, None, warnings

    def fetch_daily_basic(
        self, ticker: str
    ) -> tuple[dict[str, Any] | None, list[str]]:
        """取最新 daily_basic（pe_ttm / pb / close）。积分不足时返回 None。"""
        warnings: list[str] = []
        pro = self._api()
        if pro is None:
            if not self.token:
                warnings.append("tushare_skip:missing_token")
            else:
                warnings.append("tushare_skip:import_failed")
            return None, warnings
        ts_code = to_ts_code(ticker)
        end = date.today()
        start = end - timedelta(days=30)
        try:
            frame = pro.daily_basic(
                ts_code=ts_code,
                start_date=start.strftime("%Y%m%d"),
                end_date=end.strftime("%Y%m%d"),
                fields="ts_code,trade_date,close,pe_ttm,pb",
            )
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"tushare_daily_basic_failed:{exc}")
            return None, warnings
        if frame is None or getattr(frame, "empty", True):
            warnings.append("tushare_daily_basic_empty")
            return None, warnings
        try:
            if "trade_date" in frame.columns:
                frame = frame.sort_values("trade_date")
            last = frame.iloc[-1]
            raw_date = str(last.get("trade_date") or "")
            as_of = (
                f"{raw_date[:4]}-{raw_date[4:6]}-{raw_date[6:8]}"
                if len(raw_date) == 8
                else raw_date
            )
            out: dict[str, Any] = {"as_of": as_of, "ts_code": ts_code}
            if last.get("close") is not None:
                out["close"] = float(last["close"])
            if last.get("pe_ttm") is not None:
                try:
                    out["pe_ttm"] = float(last["pe_ttm"])
                except (TypeError, ValueError):
                    pass
            if last.get("pb") is not None:
                try:
                    out["pb"] = float(last["pb"])
                except (TypeError, ValueError):
                    pass
            return out, warnings
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"tushare_daily_basic_parse:{exc}")
            return None, warnings


__all__ = ["TushareClient", "to_ts_code"]
