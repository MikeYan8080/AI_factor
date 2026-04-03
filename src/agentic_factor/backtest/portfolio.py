from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger


TRADING_DAYS_PER_YEAR = 252


@dataclass
class PortfolioStats:
    gross_return: float
    net_return: float
    gross_sharpe: float
    net_sharpe: float
    turnover: float
    max_drawdown: float
    n_trades: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "gross_return": self.gross_return,
            "net_return": self.net_return,
            "gross_sharpe": self.gross_sharpe,
            "net_sharpe": self.net_sharpe,
            "turnover": self.turnover,
            "max_drawdown": self.max_drawdown,
            "n_trades": self.n_trades,
        }


class PortfolioConstructor:
    """组合构建器"""

    def __init__(
        self,
        n_quantiles: int = 10,
        transaction_cost_bps: float = 6.0,
    ):
        self.n_quantiles = n_quantiles
        self.transaction_cost = transaction_cost_bps / 10000.0

    def construct_quantile_portfolios(
        self,
        signal: pd.Series,
        returns: pd.Series,
    ) -> dict[int, pd.Series]:
        if not isinstance(signal.index, pd.MultiIndex):
            raise ValueError("Signal must have MultiIndex (date, stock_code)")

        portfolios = {}
        dates = signal.index.get_level_values("date").unique()

        for q in range(self.n_quantiles):
            portfolios[q] = []

        for date in dates:
            date_signal = signal.xs(date, level="date")
            date_returns = (
                returns.xs(date, level="date")
                if isinstance(returns.index, pd.MultiIndex)
                else returns
            )

            valid_idx = date_signal.dropna().index
            if len(valid_idx) < self.n_quantiles * 2:
                for q in range(self.n_quantiles):
                    portfolios[q].append({"date": date, "return": 0.0})
                continue

            date_signal = date_signal[valid_idx]
            date_returns = (
                date_returns[valid_idx]
                if isinstance(date_returns.index, pd.MultiIndex)
                else date_returns.loc[valid_idx]
            )

            try:
                quantile_labels = pd.qcut(
                    date_signal, self.n_quantiles, labels=False, duplicates="drop"
                )
            except ValueError:
                for q in range(self.n_quantiles):
                    portfolios[q].append({"date": date, "return": 0.0})
                continue

            unique_quantiles = quantile_labels.unique()
            for q in range(self.n_quantiles):
                if q in unique_quantiles:
                    q_returns = date_returns[quantile_labels == q]
                    portfolios[q].append(
                        {
                            "date": date,
                            "return": q_returns.mean(),
                            "stocks": q_returns.index.tolist(),
                        }
                    )
                else:
                    portfolios[q].append({"date": date, "return": 0.0})

        result = {}
        for q in range(self.n_quantiles):
            df = pd.DataFrame(portfolios[q])
            if "return" in df.columns:
                result[q] = df.set_index("date")["return"]

        return result

    def construct_ls_portfolio(
        self,
        signal: pd.Series,
        returns: pd.Series,
    ) -> pd.Series:
        portfolios = self.construct_quantile_portfolios(signal, returns)

        if 0 not in portfolios or self.n_quantiles - 1 not in portfolios:
            return pd.Series(dtype=float)

        bottom = portfolios[0]
        top = portfolios[self.n_quantiles - 1]

        ls_returns = top - bottom
        ls_returns.name = "ls_return"

        return ls_returns


class TurnoverCalculator:
    """换手率计算器"""

    def __init__(self, transaction_cost: float = 0.0003):
        self.transaction_cost = transaction_cost

    def calculate_turnover(
        self,
        positions: pd.DataFrame,
        returns: pd.Series,
    ) -> pd.Series:
        if positions.empty:
            return pd.Series(dtype=float)

        dates = positions.index.get_level_values("date").unique()
        turnover_series = []

        prev_weights = None
        prev_stocks = set()

        for i, date in enumerate(dates):
            date_positions = positions.xs(date, level="date")
            current_stocks = set(date_positions.dropna().index)
            current_weights = date_positions.dropna()

            if prev_weights is None:
                turnover = 1.0
            else:
                common_stocks = prev_stocks.intersection(current_stocks)

                weight_changes = 0.0
                for stock in common_stocks:
                    old_weight = prev_weights.get(stock, 0.0)
                    new_weight = current_weights.get(stock, 0.0)
                    weight_changes += abs(new_weight - old_weight)

                for stock in prev_stocks - current_stocks:
                    weight_changes += abs(prev_weights.get(stock, 0.0))

                for stock in current_stocks - prev_stocks:
                    weight_changes += abs(current_weights.get(stock, 0.0))

                turnover = weight_changes

            turnover_series.append({"date": date, "turnover": turnover})

            prev_weights = current_weights.to_dict()
            prev_stocks = current_stocks

        return pd.DataFrame(turnover_series).set_index("date")["turnover"]

    def calculate_net_returns(
        self,
        gross_returns: pd.Series,
        turnover: pd.Series,
    ) -> pd.Series:
        aligned = gross_returns.align(turnover, join="inner")
        gross = aligned[0]
        turn = aligned[1]

        net_returns = gross - self.transaction_cost * turn
        net_returns.name = "net_return"

        return net_returns


class BacktestEngine:
    """回测引擎"""

    def __init__(
        self,
        n_quantiles: int = 10,
        transaction_cost_bps: float = 6.0,
    ):
        self.constructor = PortfolioConstructor(
            n_quantiles=n_quantiles,
            transaction_cost_bps=transaction_cost_bps,
        )
        self.turnover_calc = TurnoverCalculator(transaction_cost=transaction_cost_bps / 20000.0)

    def run(
        self,
        signal: pd.Series,
        returns: pd.Series,
    ) -> tuple[pd.Series, pd.Series, PortfolioStats]:
        ls_returns = self.constructor.construct_ls_portfolio(signal, returns)

        if ls_returns.empty:
            return (
                ls_returns,
                pd.Series(),
                PortfolioStats(
                    gross_return=0.0,
                    net_return=0.0,
                    gross_sharpe=0.0,
                    net_sharpe=0.0,
                    turnover=0.0,
                    max_drawdown=0.0,
                    n_trades=0,
                ),
            )

        turnover = pd.Series([1.0] * len(ls_returns), index=ls_returns.index)
        turnover.iloc[0] = 2.0

        net_returns = self.turnover_calc.calculate_net_returns(ls_returns, turnover)

        gross_sharpe = self._calc_sharpe(ls_returns)
        net_sharpe = self._calc_sharpe(net_returns)

        stats = PortfolioStats(
            gross_return=(1 + ls_returns.mean()) ** TRADING_DAYS_PER_YEAR - 1,
            net_return=(1 + net_returns.mean()) ** TRADING_DAYS_PER_YEAR - 1,
            gross_sharpe=gross_sharpe,
            net_sharpe=net_sharpe,
            turnover=turnover.mean() * TRADING_DAYS_PER_YEAR,
            max_drawdown=self._calc_max_drawdown(net_returns),
            n_trades=len(ls_returns),
        )

        return ls_returns, net_returns, stats

    def _calc_sharpe(self, returns: pd.Series) -> float:
        if returns.std() == 0:
            return 0.0
        return returns.mean() / returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)

    def _calc_max_drawdown(self, returns: pd.Series) -> float:
        cum_returns = (1 + returns).cumprod()
        running_max = cum_returns.cummax()
        drawdown = (cum_returns - running_max) / running_max
        return drawdown.min()
