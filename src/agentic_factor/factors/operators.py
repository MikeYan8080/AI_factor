from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd


class Operators:
    """因子算子库"""

    @staticmethod
    def ts_mean(x: pd.Series, window: int) -> pd.Series:
        return x.rolling(window, min_periods=window // 2).mean()

    @staticmethod
    def ts_sum(x: pd.Series, window: int) -> pd.Series:
        return x.rolling(window, min_periods=window // 2).sum()

    @staticmethod
    def ts_std(x: pd.Series, window: int) -> pd.Series:
        return x.rolling(window, min_periods=window // 2).std()

    @staticmethod
    def ts_max(x: pd.Series, window: int) -> pd.Series:
        return x.rolling(window, min_periods=window // 2).max()

    @staticmethod
    def ts_min(x: pd.Series, window: int) -> pd.Series:
        return x.rolling(window, min_periods=window // 2).min()

    @staticmethod
    def ts_delay(x: pd.Series, period: int) -> pd.Series:
        if period >= 0:
            raise ValueError(f"ts_delay period must be negative (no future data), got {period}")
        return x.shift(-period)

    @staticmethod
    def ts_delta(x: pd.Series, period: int) -> pd.Series:
        return x - x.shift(period)

    @staticmethod
    def ts_rank(x: pd.Series, window: int) -> pd.Series:
        return x.rolling(window, min_periods=window // 2).apply(
            lambda s: s.rank(pct=True).iloc[-1] if len(s) > 0 else np.nan
        )

    @staticmethod
    def cs_rank(x: pd.Series) -> pd.Series:
        return x.rank(pct=True)

    @staticmethod
    def cs_zscore(x: pd.Series) -> pd.Series:
        mean = x.mean()
        std = x.std()
        if std == 0 or pd.isna(std):
            return pd.Series(0.0, index=x.index)
        return (x - mean) / std

    @staticmethod
    def cs_decay(x: pd.Series, window: int = 5) -> pd.Series:
        weights = np.exp(np.linspace(-1, 0, window))
        weights = weights / weights.sum()
        return x.rolling(window, min_periods=1).apply(lambda s: (s * weights[-len(s) :]).sum())

    @staticmethod
    def add(a: pd.Series | float, b: pd.Series | float) -> pd.Series:
        return a + b

    @staticmethod
    def sub(a: pd.Series | float, b: pd.Series | float) -> pd.Series:
        return a - b

    @staticmethod
    def mul(a: pd.Series | float, b: pd.Series | float) -> pd.Series:
        return a * b

    @staticmethod
    def div(a: pd.Series | float, b: pd.Series | float) -> pd.Series:
        result = a / b
        result = result.replace([np.inf, -np.inf], np.nan)
        return result

    @staticmethod
    def abs_(x: pd.Series) -> pd.Series:
        return x.abs()

    @staticmethod
    def sign(x: pd.Series) -> pd.Series:
        return np.sign(x)

    @staticmethod
    def neg(x: pd.Series) -> pd.Series:
        return -x

    @staticmethod
    def log(x: pd.Series) -> pd.Series:
        return np.log(x.abs().replace(0, np.nan))

    @staticmethod
    def power(x: pd.Series, exp: float) -> pd.Series:
        return np.power(x, exp)

    @staticmethod
    def if_(cond: pd.Series, a: pd.Series | float, b: pd.Series | float) -> pd.Series:
        return np.where(cond, a, b)


OPERATOR_MAP: dict[str, Callable] = {
    "Ts_Mean": Operators.ts_mean,
    "Ts_Sum": Operators.ts_sum,
    "Ts_Std": Operators.ts_std,
    "Ts_Max": Operators.ts_max,
    "Ts_Min": Operators.ts_min,
    "Ts_Delay": Operators.ts_delay,
    "Ts_Delta": Operators.ts_delta,
    "Ts_Rank": Operators.ts_rank,
    "Cs_Rank": Operators.cs_rank,
    "Cs_Zscore": Operators.cs_zscore,
    "Cs_Decay": Operators.cs_decay,
    "Add": Operators.add,
    "Sub": Operators.sub,
    "Mul": Operators.mul,
    "Div": Operators.div,
    "Abs": Operators.abs_,
    "Sign": Operators.sign,
    "Neg": Operators.neg,
    "Log": Operators.log,
    "Power": Operators.power,
    "If": Operators.if_,
}

ALLOWED_OPERATORS = set(OPERATOR_MAP.keys())

BASE_FEATURES = {
    "ret_1d",
    "mkt_ret",
    "close_px",
    "volume",
    "vol_ratio",
    "realized_vol_20d",
    "px_to_ma",
    "mkt_vol",
    "vol_growth",
    "spread_proxy",
}
