"""數值常數檢查輔助函式。"""

from __future__ import annotations

from scipy.optimize import minimize_scalar
from scipy.special import j0


def j0_first_ring_ratio() -> float:
    """J₀² 第一亮環峰值（相對中心 = 1），約 0.16225。"""
    res = minimize_scalar(lambda x: -j0(x) ** 2, bounds=(3.0, 4.5), method="bounded")
    return float(-res.fun)
