from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from agentic_factor.utils.finance import (
    TRADING_DAYS_PER_YEAR,
    calc_calmar_ratio,
    calc_max_drawdown,
    calc_sharpe_ratio,
    calc_sortino_ratio,
)


@dataclass
class FactorMetrics:
    name: str
    expression: str
    ic_mean: float
    ic_std: float
    ic_tstat: float
    ic_ir: float
    sharpe: float
    sortino: float
    calmar: float
    max_drawdown: float
    annual_return: float
    annual_vol: float
    turnover: float
    n_observations: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "expression": self.expression,
            "ic_mean": self.ic_mean,
            "ic_std": self.ic_std,
            "ic_tstat": self.ic_tstat,
            "ic_ir": self.ic_ir,
            "sharpe": self.sharpe,
            "sortino": self.sortino,
            "calmar": self.calmar,
            "max_drawdown": self.max_drawdown,
            "annual_return": self.annual_return,
            "annual_vol": self.annual_vol,
            "turnover": self.turnover,
            "n_observations": self.n_observations,
        }


class ICEvaluator:
    """IC (Information Coefficient) 评估器"""

    def __init__(self, returns: pd.Series):
        self.returns = returns

    def calculate_daily_ic(
        self,
        factor: pd.Series,
    ) -> pd.Series:
        aligned_factor = factor.align(self.returns, join="inner")[0]
        aligned_returns = self.returns.align(factor, join="inner")[0]

        if isinstance(aligned_factor.index, pd.MultiIndex):
            ic_series = aligned_factor.groupby(level="date").apply(
                lambda g: self._calc_rank_ic(g.droplevel("date"), aligned_returns.loc[g.index])
            )
        else:
            ic_series = self._calc_rank_ic(aligned_factor, aligned_returns)

        return ic_series

    def _calc_rank_ic(
        self,
        factor: pd.Series,
        returns: pd.Series,
    ) -> float:
        factor_rank = factor.rank()
        returns_rank = returns.rank()

        if len(factor_rank) < 10:
            return np.nan

        return factor_rank.corr(returns_rank)

    def calculate_metrics(
        self,
        factor: pd.Series,
        name: str = "factor",
        expression: str = "",
    ) -> FactorMetrics:
        ic_series = self.calculate_daily_ic(factor)

        ic_mean = ic_series.mean()
        ic_std = ic_series.std()
        n_obs = ic_series.count()

        if ic_std > 0 and n_obs > 0:
            ic_tstat = ic_mean / (ic_std / np.sqrt(n_obs))
            ic_ir = ic_mean / ic_std
        else:
            ic_tstat = 0.0
            ic_ir = 0.0

        ls_returns = self._calculate_ls_returns(factor)

        sharpe = calc_sharpe_ratio(ls_returns)
        sortino = calc_sortino_ratio(ls_returns)
        max_dd = calc_max_drawdown(ls_returns)
        calmar = calc_calmar_ratio(ls_returns)

        annual_return = (1 + ls_returns.mean()) ** TRADING_DAYS_PER_YEAR - 1
        annual_vol = ls_returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)

        return FactorMetrics(
            name=name,
            expression=expression,
            ic_mean=ic_mean,
            ic_std=ic_std,
            ic_tstat=ic_tstat,
            ic_ir=ic_ir,
            sharpe=sharpe,
            sortino=sortino,
            calmar=calmar,
            max_drawdown=max_dd,
            annual_return=annual_return,
            annual_vol=annual_vol,
            turnover=0.0,
            n_observations=n_obs,
        )

    def _calculate_ls_returns(
        self,
        factor: pd.Series,
        n_quantiles: int = 10,
    ) -> pd.Series:
        if isinstance(factor.index, pd.MultiIndex):
            dates = factor.index.get_level_values("date").unique()
            ls_returns = []

            for date in dates:
                date_factor = factor.xs(date, level="date")
                date_returns = self.returns.xs(date, level="date")

                valid_idx = date_factor.dropna().index.intersection(date_returns.dropna().index)
                if len(valid_idx) < n_quantiles * 2:
                    continue

                date_factor = date_factor[valid_idx]
                date_returns = date_returns[valid_idx]

                quantile_labels = pd.qcut(date_factor, n_quantiles, labels=False, duplicates="drop")

                top_decile = date_returns[quantile_labels == quantile_labels.max()]
                bottom_decile = date_returns[quantile_labels == quantile_labels.min()]

                ls_ret = top_decile.mean() - bottom_decile.mean()
                ls_returns.append({"date": date, "ls_return": ls_ret})

            return pd.DataFrame(ls_returns).set_index("date")["ls_return"]

        return pd.Series(dtype=float)


class Gatekeeper:
    """因子门控选择器"""

    def __init__(
        self,
        tau_sig: float = 3.0,
        tau_econ: float = 1.0,
        tau_fail: float = 1.0,
    ):
        self.tau_sig = tau_sig
        self.tau_econ = tau_econ
        self.tau_fail = tau_fail

    def evaluate(self, metrics: FactorMetrics) -> str:
        abs_tstat = abs(metrics.ic_tstat)

        if abs_tstat >= self.tau_sig and metrics.sharpe >= self.tau_econ:
            return "Promote"
        elif abs_tstat < self.tau_fail:
            return "Retire"
        else:
            return "Hold"

    def filter_factors(
        self,
        factors_metrics: list[FactorMetrics],
    ) -> tuple[list[FactorMetrics], list[FactorMetrics], list[FactorMetrics]]:
        promoted = []
        retired = []
        hold = []

        for m in factors_metrics:
            decision = self.evaluate(m)
            if decision == "Promote":
                promoted.append(m)
            elif decision == "Retire":
                retired.append(m)
            else:
                hold.append(m)

        return promoted, retired, hold
