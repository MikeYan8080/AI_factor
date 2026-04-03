from __future__ import annotations

import numpy as np
import pandas as pd


TRADING_DAYS_PER_YEAR = 252
TRADING_DAYS_PER_MONTH = 21


def winsorize(series: pd.Series, lower: float = 0.01, upper: float = 0.99) -> pd.Series:
    """Winsorize series at given percentiles."""
    lower_val = series.quantile(lower)
    upper_val = series.quantile(upper)
    return series.clip(lower=lower_val, upper=upper_val)


def cs_zscore(df: pd.DataFrame | pd.Series, axis: int = 0) -> pd.DataFrame | pd.Series:
    """Cross-sectional z-score normalization."""
    if isinstance(df, pd.Series):
        return (df - df.mean()) / df.std()
    return df.sub(df.mean(axis=axis), axis=1 - axis).div(df.std(axis=axis), axis=1 - axis)


def cs_rank(df: pd.DataFrame | pd.Series, axis: int = 0) -> pd.DataFrame | pd.Series:
    """Cross-sectional rank (0-1)."""
    if isinstance(df, pd.Series):
        return df.rank(pct=True)
    return df.rank(pct=True, axis=axis)


def calc_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Calculate log returns from prices."""
    return np.log(prices / prices.shift(1))


def calc_simple_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Calculate simple returns from prices."""
    return prices.pct_change()


def annualize_returns(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Annualize returns."""
    return (1 + returns.mean()) ** periods_per_year - 1


def annualize_volatility(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Annualize volatility."""
    return returns.std() * np.sqrt(periods_per_year)


def calc_sharpe_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    """Calculate Sharpe ratio."""
    excess_returns = returns - risk_free_rate / periods_per_year
    if excess_returns.std() == 0:
        return 0.0
    return excess_returns.mean() / excess_returns.std() * np.sqrt(periods_per_year)


def calc_max_drawdown(returns: pd.Series) -> float:
    """Calculate maximum drawdown."""
    cum_returns = (1 + returns).cumprod()
    running_max = cum_returns.cummax()
    drawdown = (cum_returns - running_max) / running_max
    return drawdown.min()


def calc_sortino_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    """Calculate Sortino ratio."""
    excess_returns = returns - risk_free_rate / periods_per_year
    downside_returns = excess_returns[excess_returns < 0]
    if len(downside_returns) == 0 or downside_returns.std() == 0:
        return 0.0
    return excess_returns.mean() / downside_returns.std() * np.sqrt(periods_per_year)


def calc_calmar_ratio(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Calculate Calmar ratio."""
    max_dd = abs(calc_max_drawdown(returns))
    if max_dd == 0:
        return 0.0
    annual_return = annualize_returns(returns, periods_per_year)
    return annual_return / max_dd
