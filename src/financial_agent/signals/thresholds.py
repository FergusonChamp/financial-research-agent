"""分析信号阈值（rule_v1，可审计）。"""

from __future__ import annotations

# 收入/利润增长率（小数，如 0.15 = 15%）
GROWTH_HIGH = 0.15
GROWTH_MEDIUM = 0.05

# 利润率变动（百分点，小数）
MARGIN_IMPROVE = 0.005
MARGIN_DETERIORATE = -0.005

# ROE 水平（小数）
ROE_HIGH = 0.18
ROE_MEDIUM = 0.10

# PE / PB 相对档位（非买卖建议）
PE_CHEAP = 15.0
PE_RICH = 35.0
PB_CHEAP = 1.5
PB_RICH = 6.0

# 杠杆（资产负债率，小数）
LEVERAGE_ELEVATED = 0.65
LEVERAGE_HIGH = 0.80

# 定性证据实质长度
RISK_EVIDENCE_MIN_CHARS = 80
