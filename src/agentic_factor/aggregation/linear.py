from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from agentic_factor.utils.finance import cs_zscore


class LinearAggregator:
    """线性多因子组合"""

    def __init__(self, method: str = "equal_weight"):
        self.method = method
        self.weights: dict[str, float] = {}

    def fit(
        self,
        factors: dict[str, pd.Series],
        returns: pd.Series,
    ) -> "LinearAggregator":
        if self.method == "equal_weight":
            n_factors = len(factors)
            self.weights = {name: 1.0 / n_factors for name in factors}
        elif self.method == "ic_weight":
            ic_values = {}
            for name, factor in factors.items():
                aligned = factor.align(returns, join="inner")[0]
                aligned_ret = returns.align(factor, join="inner")[0]

                if isinstance(aligned.index, pd.MultiIndex):
                    ic_series = aligned.groupby(level="date").apply(
                        lambda g: (
                            g.droplevel("date")
                            .rank()
                            .corr(aligned_ret.loc[g.index].droplevel("date").rank())
                        )
                    )
                else:
                    ic_series = pd.Series(dtype=float)

                ic_values[name] = ic_series.mean()

            total_ic = sum(abs(ic) for ic in ic_values.values())
            if total_ic > 0:
                self.weights = {name: abs(ic) / total_ic for name, ic in ic_values.items()}
            else:
                n_factors = len(factors)
                self.weights = {name: 1.0 / n_factors for name in factors}

        logger.info(f"Linear aggregator fitted with {self.method} method")
        return self

    def transform(
        self,
        factors: dict[str, pd.Series],
    ) -> pd.Series:
        if not self.weights:
            raise ValueError("Aggregator not fitted. Call fit() first.")

        signals = []
        for name, factor in factors.items():
            weight = self.weights.get(name, 0.0)
            if weight == 0:
                continue

            standardized = self._standardize_cross_section(factor)
            signals.append(standardized * weight)

        if not signals:
            return pd.Series(dtype=float)

        combined = pd.concat(signals, axis=1).sum(axis=1)
        combined.name = "combined_signal"

        return combined

    def fit_transform(
        self,
        factors: dict[str, pd.Series],
        returns: pd.Series,
    ) -> pd.Series:
        self.fit(factors, returns)
        return self.transform(factors)

    def _standardize_cross_section(self, factor: pd.Series) -> pd.Series:
        if isinstance(factor.index, pd.MultiIndex):
            return (
                factor.groupby(level="date")
                .apply(lambda g: cs_zscore(g.droplevel("date")))
                .reset_index(level=0, drop=True)
            )
        return cs_zscore(factor)

    def get_weights(self) -> dict[str, float]:
        return self.weights
