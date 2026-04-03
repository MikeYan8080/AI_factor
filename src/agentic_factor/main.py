"""
Agentic AI Factor Investment Framework
主入口模块
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from loguru import logger

from agentic_factor.aggregation.linear import LinearAggregator
from agentic_factor.aggregation.lgbm_model import LightGBMAggregator
from agentic_factor.backtest.evaluator import FactorMetrics, Gatekeeper, ICEvaluator
from agentic_factor.backtest.portfolio import BacktestEngine
from agentic_factor.backtest.reporting import PerformanceReporter
from agentic_factor.backtest.visualization import Visualizer
from agentic_factor.data.loader import AKShareDataLoader
from agentic_factor.data.preprocess import DataProcessor
from agentic_factor.factors.calculator import FactorCalculator
from agentic_factor.llm_agent.agent import FactorDiscoveryAgent
from agentic_factor.llm_agent.client import DeepSeekClient
from agentic_factor.utils.config import load_config
from agentic_factor.utils.finance import TRADING_DAYS_PER_YEAR


class FactorInvestmentFramework:
    """因子投资框架主类"""

    def __init__(self, config_path: str | None = None):
        self.config = load_config(config_path)

        np.random.seed(self.config.get("random_seed", 42))

        self.data_loader = AKShareDataLoader(
            start_date=self.config["data"]["start_date"],
            end_date=self.config["data"]["end_date"],
            cache_dir=self.config["data"]["raw_data_dir"],
        )

        self.data_processor = DataProcessor(
            min_price=self.config["data"]["stock_pool"]["min_price"],
            min_listing_days=self.config["data"]["stock_pool"]["min_listing_days"],
            exclude_st=self.config["data"]["stock_pool"]["exclude_st"],
        )

        self.gatekeeper = Gatekeeper(
            tau_sig=self.config["gatekeeper"]["tau_sig"],
            tau_econ=self.config["gatekeeper"]["tau_econ"],
            tau_fail=self.config["gatekeeper"]["tau_fail"],
        )

        self.backtest_engine = BacktestEngine(
            n_quantiles=self.config["backtest"]["n_quantiles"],
            transaction_cost_bps=self.config["backtest"]["transaction_cost_bps"],
        )

        self.reporter = PerformanceReporter()
        self.visualizer = Visualizer()

        self.data: pd.DataFrame | None = None
        self.returns: pd.Series | None = None
        self.factor_library: list[FactorMetrics] = []

    def load_data(self, force_refresh: bool = False) -> pd.DataFrame:
        cached = self.data_loader.load_cached_data()

        if cached is not None and not force_refresh:
            logger.info("Using cached data")
            self.data = self.data_processor.prepare_data(cached)
        else:
            logger.info("Downloading fresh data...")
            raw_data = self.data_loader.get_all_stocks_daily()
            self.data = self.data_processor.prepare_data(raw_data)

        if self.data is not None:
            if "target_ret" in self.data.columns:
                self.returns = self.data["target_ret"].copy()
            elif "ret" in self.data.columns:
                self.returns = self.data["ret"].copy()

        return self.data

    def discover_factors(
        self,
        max_iterations: int | None = None,
        factors_per_round: int | None = None,
    ) -> list[FactorMetrics]:
        if self.data is None:
            raise ValueError("Data not loaded. Call load_data() first.")

        agent = FactorDiscoveryAgent(
            data=self.data,
            returns=self.returns,
            max_iterations=max_iterations or self.config["llm_agent"]["max_iterations"],
            factors_per_round=factors_per_round or self.config["llm_agent"]["factors_per_round"],
            max_factor_library=self.config["llm_agent"]["max_factor_library"],
            tau_sig=self.config["gatekeeper"]["tau_sig"],
            tau_econ=self.config["gatekeeper"]["tau_econ"],
            tau_fail=self.config["gatekeeper"]["tau_fail"],
        )

        self.factor_library = agent.run()

        agent.save_state("logs/agent_state.json")

        return self.factor_library

    def backtest_factors(
        self,
        factor_metrics: list[FactorMetrics] | None = None,
    ) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
        if self.data is None or self.returns is None:
            raise ValueError("Data not loaded. Call load_data() first.")

        metrics = factor_metrics or self.factor_library
        if not metrics:
            raise ValueError("No factors to backtest")

        calculator = FactorCalculator(self.data)

        factors = {}
        for m in metrics:
            try:
                factor = calculator.calculate(m.expression)
                factors[m.name] = factor
            except Exception as e:
                logger.warning(f"Failed to calculate {m.name}: {e}")

        aggregator = LinearAggregator(method="equal_weight")
        combined_signal = aggregator.fit_transform(factors, self.returns)

        ls_returns, net_returns, stats = self.backtest_engine.run(combined_signal, self.returns)

        performance_df = self.reporter.generate_portfolio_report(
            ls_returns, net_returns, stats.to_dict()
        )

        return performance_df, {"ls_return": ls_returns, "net_return": net_returns}

    def train_ml_model(
        self,
        factor_metrics: list[FactorMetrics] | None = None,
    ) -> LightGBMAggregator:
        if self.data is None or self.returns is None:
            raise ValueError("Data not loaded. Call load_data() first.")

        metrics = factor_metrics or self.factor_library
        if not metrics:
            raise ValueError("No factors for ML model")

        calculator = FactorCalculator(self.data)

        factors = {}
        for m in metrics:
            try:
                factor = calculator.calculate(m.expression)
                factors[m.name] = factor
            except Exception as e:
                logger.warning(f"Failed to calculate {m.name}: {e}")

        lgbm_params = self.config.get("lightgbm", {})
        model = LightGBMAggregator(
            params=lgbm_params,
            training_window_years=lgbm_params.get("training_window_years", 3),
        )

        model.fit(factors, self.returns)
        model.save("models/lgbm_factor_model.txt")

        importance = model.get_feature_importance()
        logger.info(f"Feature importance:\n{importance.head(10)}")

        return model

    def generate_reports(self, returns_dict: dict[str, pd.Series]) -> None:
        if "ls_return" in returns_dict:
            self.visualizer.plot_cumulative_returns(
                returns_dict["ls_return"],
                title="多空组合累计收益",
            )
            self.visualizer.plot_drawdown(
                returns_dict["ls_return"],
                title="多空组合回撤",
            )

        metrics_df = pd.DataFrame([m.to_dict() for m in self.factor_library])
        if not metrics_df.empty:
            self.visualizer.plot_factor_comparison(metrics_df)


def main():
    logger.add("logs/agentic_factor.log", rotation="10 MB")

    logger.info("Initializing Factor Investment Framework...")
    framework = FactorInvestmentFramework()

    logger.info("Step 1: Loading data...")
    framework.load_data()

    logger.info("Step 2: Discovering factors via LLM agent...")
    factors = framework.discover_factors(max_iterations=3)
    logger.info(f"Discovered {len(factors)} factors")

    logger.info("Step 3: Backtesting factors...")
    perf_df, returns_dict = framework.backtest_factors()
    logger.info(
        f"Backtest complete. Gross Sharpe: {perf_df['gross_return'].mean() * 252 / (perf_df['gross_return'].std() * np.sqrt(252)):.2f}"
    )

    logger.info("Step 4: Training ML model...")
    model = framework.train_ml_model()

    logger.info("Step 5: Generating reports...")
    framework.generate_reports(returns_dict)

    logger.success("Pipeline complete!")


if __name__ == "__main__":
    main()
