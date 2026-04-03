from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger


class PerformanceReporter:
    """绩效报告生成器"""

    def __init__(self, output_dir: str | Path = "reports"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_factor_report(
        self,
        metrics_list: list[dict[str, Any]],
        filename: str = "factor_performance.csv",
    ) -> pd.DataFrame:
        df = pd.DataFrame(metrics_list)

        df = df.sort_values("ic_tstat", ascending=False)

        output_path = self.output_dir / filename
        df.to_csv(output_path, index=False, encoding="utf-8-sig")
        logger.info(f"Factor report saved to {output_path}")

        return df

    def generate_portfolio_report(
        self,
        ls_returns: pd.Series,
        net_returns: pd.Series,
        stats: dict[str, Any],
        filename: str = "portfolio_performance.csv",
    ) -> pd.DataFrame:
        performance_data = {
            "date": ls_returns.index,
            "gross_return": ls_returns.values,
            "net_return": net_returns.values,
            "cumulative_gross": (1 + ls_returns).cumprod().values,
            "cumulative_net": (1 + net_returns).cumprod().values,
        }

        df = pd.DataFrame(performance_data)

        output_path = self.output_dir / filename
        df.to_csv(output_path, index=False, encoding="utf-8-sig")
        logger.info(f"Portfolio report saved to {output_path}")

        summary_path = self.output_dir / "portfolio_summary.csv"
        summary_df = pd.DataFrame([stats])
        summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

        return df

    def generate_quantile_report(
        self,
        quantile_returns: dict[int, pd.Series],
        filename: str = "quantile_performance.csv",
    ) -> pd.DataFrame:
        records = []

        for quantile, returns in quantile_returns.items():
            ann_return = (1 + returns.mean()) ** 252 - 1
            ann_vol = returns.std() * np.sqrt(252)
            sharpe = ann_return / ann_vol if ann_vol > 0 else 0
            max_dd = self._calc_max_drawdown(returns)

            records.append(
                {
                    "quantile": quantile,
                    "annual_return": ann_return,
                    "annual_volatility": ann_vol,
                    "sharpe_ratio": sharpe,
                    "max_drawdown": max_dd,
                }
            )

        df = pd.DataFrame(records)
        df = df.sort_values("quantile")

        output_path = self.output_dir / filename
        df.to_csv(output_path, index=False, encoding="utf-8-sig")
        logger.info(f"Quantile report saved to {output_path}")

        return df

    def _calc_max_drawdown(self, returns: pd.Series) -> float:
        cum_returns = (1 + returns).cumprod()
        running_max = cum_returns.cummax()
        drawdown = (cum_returns - running_max) / running_max
        return drawdown.min()


class AlphaAnalyzer:
    """Alpha分析器"""

    def __init__(self, risk_free_rate: float = 0.02):
        self.risk_free_rate = risk_free_rate

    def calculate_alpha(
        self,
        strategy_returns: pd.Series,
        factor_returns: dict[str, pd.Series],
    ) -> dict[str, dict[str, float]]:
        results = {}

        for model_name, factors in factor_returns.items():
            X = self._prepare_regression_factors(factors, strategy_returns.index)
            y = strategy_returns.reindex(X.index)

            if len(X) == 0 or len(y) == 0:
                results[model_name] = {"alpha": np.nan, "t_stat": np.nan}
                continue

            y_excess = y - self.risk_free_rate / 252

            X_with_const = np.column_stack([np.ones(len(X)), X.values])

            try:
                coeffs = np.linalg.lstsq(X_with_const, y_excess.values, rcond=None)[0]
                residuals = y_excess.values - X_with_const @ coeffs

                n = len(y)
                k = X.shape[1] + 1
                mse = np.sum(residuals**2) / (n - k)

                var_cov = mse * np.linalg.inv(X_with_const.T @ X_with_const)
                se_alpha = np.sqrt(var_cov[0, 0])

                t_stat = coeffs[0] / se_alpha if se_alpha > 0 else 0

                results[model_name] = {
                    "alpha": coeffs[0] * 252,
                    "t_stat": t_stat,
                    "r_squared": 1 - np.var(residuals) / np.var(y_excess.values),
                }
            except Exception as e:
                logger.warning(f"Failed to calculate alpha for {model_name}: {e}")
                results[model_name] = {"alpha": np.nan, "t_stat": np.nan}

        return results

    def _prepare_regression_factors(
        self,
        factors: pd.Series | pd.DataFrame,
        index: pd.DatetimeIndex,
    ) -> pd.DataFrame:
        if isinstance(factors, pd.Series):
            return pd.DataFrame({"factor": factors}).reindex(index).dropna()

        return factors.reindex(index).dropna()
