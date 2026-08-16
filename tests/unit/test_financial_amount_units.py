"""财务金额量纲一致性回归测试。

背景：THS（financial_provider）与东财（statements_provider）金额曾出现
「元 / 亿元」量纲不一致，导致 ROE 等比率计算放大 1e8 倍。此文件锁定
两处解析函数统一为「亿元」。
"""

from __future__ import annotations

from financial_agent.providers.ashare.financial_provider import _to_yi_amount
from financial_agent.providers.ashare.statements_provider import _to_yi


def test_statements_to_yi_unconditional_divide():
    """东财报表为元，无条件 /1e8 得到亿元。"""
    assert _to_yi(36_374_000_000) == 363.74
    assert _to_yi(1_000_000_000) == 10.0
    # 小金额也不再因启发式阈值而漏除
    assert _to_yi(5_000) == 0.00005
    assert _to_yi("36,374,000,000") == 363.74


def test_statements_to_yi_none_passthrough():
    assert _to_yi(None) is None
    assert _to_yi("") is None
    assert _to_yi("-") is None


def test_financial_to_yi_amount_from_raw_yuan():
    """THS 原始金额为元，_to_yi_amount 统一转为亿元。"""
    assert _to_yi_amount(36_374_000_000) == 363.74
    assert _to_yi_amount(1_000_000_000) == 10.0


def test_financial_to_yi_amount_from_yi_suffix():
    """THS 带「亿」后缀的字符串也归一为亿元。"""
    assert _to_yi_amount("363.74亿") == 363.74
    assert _to_yi_amount("1.47亿") == 1.47


def test_financial_to_yi_amount_none_passthrough():
    assert _to_yi_amount(None) is None
    assert _to_yi_amount("") is None
    assert _to_yi_amount("-") is None


def test_roe_ratio_units_consistent():
    """净利与权益同量纲（亿元）时 ROE 为合理小数（≈15%）。"""
    net_profit = _to_yi_amount(36_374_000_000)  # 363.74 亿元
    equity = _to_yi(245_200_000_000)  # 2452 亿元
    roe = net_profit / equity
    assert 0.10 < roe < 0.20
