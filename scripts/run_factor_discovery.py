"""
因子发现演示脚本
使用LLM Agent发现新因子
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pandas as pd
from loguru import logger

from agentic_factor.backtest.evaluator import ICEvaluator
from agentic_factor.data.loader import AKShareDataLoader
from agentic_factor.data.preprocess import DataProcessor
from agentic_factor.factors.calculator import FactorCalculator
from agentic_factor.llm_agent.agent import FactorDiscoveryAgent
from agentic_factor.utils.config import load_config


def demo_factor_discovery():
    logger.add("logs/factor_discovery.log", rotation="10 MB")

    config = load_config()

    processed_path = Path(config["data"]["processed_data_dir"]) / "stocks_processed.parquet"

    if processed_path.exists():
        logger.info(f"Loading processed data from {processed_path}")
        data = pd.read_parquet(processed_path)
    else:
        logger.warning("Processed data not found. Please run download_data.py first.")
        return

    returns = data["target_ret"].copy()

    sample_data = data.sample(n=min(100000, len(data)), random_state=42)

    logger.info("Initializing Factor Discovery Agent...")
    agent = FactorDiscoveryAgent(
        data=sample_data,
        returns=returns.loc[sample_data.index]
        if returns.index.isin(sample_data.index)
        else returns,
        max_iterations=3,
        factors_per_round=3,
        max_factor_library=20,
        tau_sig=2.0,
        tau_econ=0.5,
        tau_fail=1.0,
    )

    logger.info("Running factor discovery loop...")
    promoted_factors = agent.run()

    logger.success(f"Discovery complete! Promoted {len(promoted_factors)} factors")

    for f in promoted_factors:
        logger.info(
            f"  {f.name}: IC={f.ic_mean:.4f}, Sharpe={f.sharpe:.2f}, t(IC)={f.ic_tstat:.2f}"
        )

    agent.save_state("logs/factor_discovery_state.json")

    return promoted_factors


if __name__ == "__main__":
    demo_factor_discovery()
