from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger


class DataProcessor:
    """数据清洗和股票池筛选"""

    def __init__(
        self,
        min_price: float = 5.0,
        min_listing_days: int = 252,
        exclude_st: bool = True,
        exclude_suspended: bool = True,
    ):
        self.min_price = min_price
        self.min_listing_days = min_listing_days
        self.exclude_st = exclude_st
        self.exclude_suspended = exclude_suspended

    def clean_stock_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """清洗股票数据"""
        df = df.copy()

        df = df.reset_index()
        df = df.sort_values(["stock_code", "date"])

        df["ret"] = pd.to_numeric(df["ret"], errors="coerce")
        df["close"] = pd.to_numeric(df["close"], errors="coerce")
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce")

        df = df.dropna(subset=["ret", "close", "volume"])

        df = df.groupby("stock_code").filter(lambda x: len(x) >= self.min_listing_days)

        logger.info(f"After cleaning: {df['stock_code'].nunique()} stocks, {len(df)} records")

        return df

    def filter_stock_pool(
        self,
        df: pd.DataFrame,
        date: str | pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """根据筛选条件过滤股票池"""
        df = df.copy()

        if self.exclude_st:
            st_pattern = r"ST|st|S|S\*|SST"
            df = df[~df["name"].str.contains(st_pattern, na=False)] if "name" in df.columns else df

        df = df[df["close"] >= self.min_price]

        df = df[df["volume"] > 0]

        if date is not None:
            date = pd.Timestamp(date)
            df = df[df["date"] <= date]

            listing_counts = df.groupby("stock_code").size()
            valid_stocks = listing_counts[listing_counts >= self.min_listing_days].index
            df = df[df["stock_code"].isin(valid_stocks)]

        return df

    def calculate_base_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """计算基础特征"""
        df = df.copy()

        df = df.sort_values(["stock_code", "date"])

        df["ret_1d"] = df.groupby("stock_code")["ret"].shift(1)

        df["log_ret"] = np.log(df["close"] / df.groupby("stock_code")["close"].shift(1))

        df["vol_ratio"] = df["volume"] / df.groupby("stock_code")["volume"].transform(
            lambda x: x.rolling(20, min_periods=10).mean()
        )

        df["realized_vol_20d"] = df.groupby("stock_code")["log_ret"].transform(
            lambda x: x.rolling(20, min_periods=15).std() * np.sqrt(252)
        )

        df["px_to_ma"] = df["close"] / df.groupby("stock_code")["close"].transform(
            lambda x: x.rolling(20, min_periods=10).mean()
        )

        df["vol_growth"] = df.groupby("stock_code")["volume"].transform(
            lambda x: np.log(x / x.shift(1))
        )

        df["spread_proxy"] = 1.0 / df["close"]

        df = df.replace([np.inf, -np.inf], np.nan)

        logger.info(f"Calculated base features for {len(df)} records")

        return df

    def calculate_target(self, df: pd.DataFrame) -> pd.DataFrame:
        """计算目标变量 (下一日收益率)"""
        df = df.copy()

        df["target_ret"] = df.groupby("stock_code")["ret"].shift(-1)

        df = df.dropna(subset=["target_ret"])

        def winsorize_group(g):
            lower = g["target_ret"].quantile(0.01)
            upper = g["target_ret"].quantile(0.99)
            return g["target_ret"].clip(lower=lower, upper=upper)

        df["target_ret"] = df.groupby("date")["target_ret"].transform(winsorize_group)

        return df

    def prepare_data(
        self,
        df: pd.DataFrame,
        output_path: str | Path | None = None,
    ) -> pd.DataFrame:
        """完整数据准备流程"""
        logger.info("Starting data preparation...")

        df = self.clean_stock_data(df)
        df = self.filter_stock_pool(df)
        df = self.calculate_base_features(df)
        df = self.calculate_target(df)

        df = df.set_index(["date", "stock_code"])

        if output_path is not None:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(output_path)
            logger.info(f"Saved processed data to {output_path}")

        logger.info(f"Data preparation complete: {len(df)} records")

        return df

    def get_stock_pool_by_date(
        self,
        df: pd.DataFrame,
        date: str | pd.Timestamp,
    ) -> list[str]:
        """获取指定日期的有效股票池"""
        date = pd.Timestamp(date)

        if isinstance(df.index, pd.MultiIndex):
            stocks = df.loc[date].index.get_level_values("stock_code").unique().tolist()
        else:
            stocks = df[df["date"] == date]["stock_code"].unique().tolist()

        return stocks
