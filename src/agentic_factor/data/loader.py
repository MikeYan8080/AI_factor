from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

import akshare as ak
import numpy as np
import pandas as pd
from loguru import logger
from tqdm import tqdm


class AKShareDataLoader:
    """A股数据加载器 (基于AKShare)"""

    def __init__(
        self,
        start_date: str = "2010-01-01",
        end_date: str = "2024-12-31",
        cache_dir: str | Path = "data/raw",
    ):
        self.start_date = start_date
        self.end_date = end_date
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self._stock_list: pd.DataFrame | None = None
        self._index_data: pd.DataFrame | None = None

    def get_stock_list(self, force_refresh: bool = False) -> pd.DataFrame:
        """获取A股股票列表"""
        cache_file = self.cache_dir / "stock_list.parquet"

        if not force_refresh and cache_file.exists():
            logger.info(f"Loading stock list from cache: {cache_file}")
            return pd.read_parquet(cache_file)

        logger.info("Fetching stock list from AKShare...")

        try:
            stock_info = ak.stock_zh_a_spot_em()
            stock_info = stock_info[["代码", "名称", "最新价", "总市值"]]
            stock_info.columns = ["stock_code", "name", "price", "market_cap"]
            stock_info = stock_info[stock_info["stock_code"].str.match(r"^\d{6}$")]

            stock_info.to_parquet(cache_file)
            logger.info(f"Saved stock list to {cache_file}, total {len(stock_info)} stocks")

            return stock_info
        except Exception as e:
            logger.error(f"Failed to fetch stock list: {e}")
            raise

    def get_stock_daily(
        self,
        stock_code: str,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """获取单只股票日度行情"""
        start = start_date or self.start_date
        end = end_date or self.end_date

        try:
            df = ak.stock_zh_a_hist(
                symbol=stock_code,
                period="daily",
                start_date=start.replace("-", ""),
                end_date=end.replace("-", ""),
                adjust="qfq",
            )

            if df.empty:
                return pd.DataFrame()

            df = df.rename(
                columns={
                    "日期": "date",
                    "开盘": "open",
                    "收盘": "close",
                    "最高": "high",
                    "最低": "low",
                    "成交量": "volume",
                    "成交额": "amount",
                    "振幅": "amplitude",
                    "涨跌幅": "ret",
                    "涨跌额": "change",
                    "换手率": "turnover",
                }
            )

            df["stock_code"] = stock_code
            df["date"] = pd.to_datetime(df["date"])
            df = df.set_index(["date", "stock_code"])

            return df
        except Exception as e:
            logger.warning(f"Failed to fetch data for {stock_code}: {e}")
            return pd.DataFrame()

    def get_all_stocks_daily(
        self,
        stock_codes: list[str] | None = None,
        max_workers: int = 5,
        delay: float = 0.1,
    ) -> pd.DataFrame:
        """批量获取所有股票日度行情"""
        if stock_codes is None:
            stock_list = self.get_stock_list()
            stock_codes = stock_list["stock_code"].tolist()

        cache_file = self.cache_dir / "all_stocks_daily.parquet"

        logger.info(f"Fetching daily data for {len(stock_codes)} stocks...")

        all_data = []
        failed_codes = []

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(self.get_stock_daily, code): code for code in stock_codes}

            for future in tqdm(as_completed(futures), total=len(futures)):
                code = futures[future]
                try:
                    df = future.result()
                    if not df.empty:
                        all_data.append(df)
                    time.sleep(delay)
                except Exception as e:
                    failed_codes.append(code)
                    logger.warning(f"Failed to fetch {code}: {e}")

        if failed_codes:
            logger.warning(f"Failed to fetch {len(failed_codes)} stocks")

        if not all_data:
            logger.error("No data fetched")
            return pd.DataFrame()

        result = pd.concat(all_data)
        result = result.sort_index()

        result.to_parquet(cache_file)
        logger.info(f"Saved all stocks daily data to {cache_file}")

        return result

    def get_index_daily(self, index_code: str = "000300") -> pd.DataFrame:
        """获取指数日度数据 (默认沪深300)"""
        cache_file = self.cache_dir / f"index_{index_code}.parquet"

        if cache_file.exists():
            return pd.read_parquet(cache_file)

        logger.info(f"Fetching index {index_code} data...")

        try:
            df = ak.stock_zh_index_daily(symbol=f"sh{index_code}")
            df = df.rename(
                columns={
                    "date": "date",
                    "open": "open",
                    "close": "close",
                    "high": "high",
                    "low": "low",
                    "volume": "volume",
                }
            )
            df["date"] = pd.to_datetime(df["date"])
            df = df.set_index("date")

            df = df[df.index >= self.start_date]
            df = df[df.index <= self.end_date]

            df.to_parquet(cache_file)
            return df
        except Exception as e:
            logger.error(f"Failed to fetch index data: {e}")
            raise

    def get_trading_calendar(self) -> pd.DatetimeIndex:
        """获取交易日历"""
        cache_file = self.cache_dir / "trading_calendar.parquet"

        if cache_file.exists():
            df = pd.read_parquet(cache_file)
            return pd.to_datetime(df["date"])

        logger.info("Fetching trading calendar...")

        try:
            df = ak.tool_trade_date_hist_sina()
            df.columns = ["date"]
            df["date"] = pd.to_datetime(df["date"])
            df = df[df["date"] >= self.start_date]
            df = df[df["date"] <= self.end_date]

            df.to_parquet(cache_file)
            return pd.to_datetime(df["date"])
        except Exception as e:
            logger.error(f"Failed to fetch trading calendar: {e}")
            raise

    def load_cached_data(self) -> pd.DataFrame | None:
        """加载缓存的数据"""
        cache_file = self.cache_dir / "all_stocks_daily.parquet"
        if cache_file.exists():
            logger.info(f"Loading cached data from {cache_file}")
            return pd.read_parquet(cache_file)
        return None
