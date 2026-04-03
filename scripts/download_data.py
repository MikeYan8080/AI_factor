"""
数据下载脚本 - 使用AKShare获取A股数据
包含重试机制和多种数据源备选
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import akshare as ak
import pandas as pd
import numpy as np
from loguru import logger


def download_with_retry(func, max_retries=3, delay=2):
    """带重试的下载函数"""
    for i in range(max_retries):
        try:
            return func()
        except Exception as e:
            if i < max_retries - 1:
                logger.warning(f"Attempt {i + 1} failed: {e}, retrying in {delay}s...")
                time.sleep(delay)
                delay *= 2
            else:
                raise
    return None


def get_stock_list_safe():
    """安全获取股票列表"""
    logger.info("Fetching stock list...")

    def fetch():
        try:
            stock_info = ak.stock_zh_a_spot_em()
            return stock_info
        except Exception:
            time.sleep(2)
            stock_info = ak.stock_info_a_code_name()
            return stock_info

    return download_with_retry(fetch, max_retries=5)


def get_stock_daily_safe(stock_code, start_date, end_date):
    """安全获取单只股票数据"""

    def fetch():
        df = ak.stock_zh_a_hist(
            symbol=stock_code,
            period="daily",
            start_date=start_date.replace("-", ""),
            end_date=end_date.replace("-", ""),
            adjust="qfq",
        )
        return df

    try:
        return download_with_retry(fetch, max_retries=3, delay=1)
    except Exception as e:
        logger.debug(f"Failed to fetch {stock_code}: {e}")
        return None


def download_data():
    logger.add("logs/download.log", rotation="10 MB")

    start_date = "2020-01-01"
    end_date = "2024-12-31"

    stock_list = get_stock_list_safe()

    if stock_list is None or stock_list.empty:
        logger.error("Failed to fetch stock list, creating sample data for demo")
        return create_sample_data(start_date, end_date)

    if "代码" in stock_list.columns:
        stock_list = stock_list.rename(columns={"代码": "stock_code", "名称": "name"})
    elif "code" in stock_list.columns:
        stock_list = stock_list.rename(columns={"code": "stock_code", "name": "name"})

    stock_codes = stock_list["stock_code"].tolist()[:50]
    logger.info(f"Found {len(stock_list)} stocks, downloading first {len(stock_codes)}...")

    all_data = []
    success_count = 0

    for i, code in enumerate(stock_codes):
        if i % 10 == 0:
            logger.info(f"Progress: {i}/{len(stock_codes)}")

        df = get_stock_daily_safe(code, start_date, end_date)

        if df is not None and not df.empty:
            df = df.rename(
                columns={
                    "日期": "date",
                    "开盘": "open",
                    "收盘": "close",
                    "最高": "high",
                    "最低": "low",
                    "成交量": "volume",
                    "成交额": "amount",
                    "涨跌幅": "ret",
                    "换手率": "turnover",
                }
            )

            if "ret" not in df.columns and "close" in df.columns:
                df["ret"] = df["close"].pct_change()

            df["stock_code"] = code
            df["date"] = pd.to_datetime(df["date"])
            all_data.append(df)
            success_count += 1

        time.sleep(0.3)

    if not all_data:
        logger.error("No data downloaded, creating sample data for demo")
        return create_sample_data(start_date, end_date)

    logger.info(f"Successfully downloaded {success_count}/{len(stock_codes)} stocks")

    combined = pd.concat(all_data, ignore_index=True)
    combined = combined.sort_values(["date", "stock_code"])

    combined = calculate_features(combined)

    output_path = Path("data/processed/stocks_processed.parquet")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(output_path)

    logger.success(f"Data saved to {output_path}")
    logger.success(f"Total records: {len(combined)}, Stocks: {combined['stock_code'].nunique()}")

    return combined


def calculate_features(df):
    """计算基础特征"""
    logger.info("Calculating features...")

    df = df.sort_values(["stock_code", "date"])

    df["ret_1d"] = df.groupby("stock_code")["ret"].shift(1)

    df["close_px"] = df["close"]

    df["vol_ratio"] = df.groupby("stock_code")["volume"].transform(
        lambda x: x / x.rolling(20, min_periods=10).mean()
    )

    df["realized_vol_20d"] = df.groupby("stock_code")["ret"].transform(
        lambda x: x.rolling(20, min_periods=15).std() * np.sqrt(252)
    )

    df["px_to_ma"] = df.groupby("stock_code")["close"].transform(
        lambda x: x / x.rolling(20, min_periods=10).mean()
    )

    df["vol_growth"] = df.groupby("stock_code")["volume"].transform(
        lambda x: np.log(x / x.shift(1))
    )

    df["spread_proxy"] = 1.0 / df["close"]

    df["target_ret"] = df.groupby("stock_code")["ret"].shift(-1)

    df = df.replace([np.inf, -np.inf], np.nan)

    df = df.dropna(subset=["target_ret", "volume", "close"])

    logger.info(f"Features calculated. Final records: {len(df)}")

    return df


def create_sample_data(start_date, end_date):
    """创建示例数据用于演示"""
    logger.info("Creating sample data for demonstration...")

    np.random.seed(42)

    dates = pd.date_range(start_date, end_date, freq="B")
    dates = dates[:500]

    stocks = [f"00000{i}" for i in range(1, 51)]

    data = []
    for date in dates:
        for stock in stocks:
            base_price = 10 + np.random.randn() * 3
            ret = np.random.randn() * 0.02

            data.append(
                {
                    "date": date,
                    "stock_code": stock,
                    "open": base_price * (1 + np.random.randn() * 0.01),
                    "close": base_price * (1 + ret),
                    "high": base_price * (1 + abs(np.random.randn()) * 0.01),
                    "low": base_price * (1 - abs(np.random.randn()) * 0.01),
                    "volume": np.random.randint(100000, 10000000),
                    "amount": np.random.randint(1000000, 100000000),
                    "ret": ret,
                    "turnover": np.random.randn() * 0.05 + 0.02,
                }
            )

    df = pd.DataFrame(data)
    df = calculate_features(df)

    output_path = Path("data/processed/stocks_processed.parquet")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path)

    logger.success(f"Sample data saved to {output_path}")
    logger.success(f"Total records: {len(df)}, Stocks: {df['stock_code'].nunique()}")

    return df


if __name__ == "__main__":
    download_data()
