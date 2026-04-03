import pytest
import pandas as pd
import numpy as np

from agentic_factor.factors.operators import Operators
from agentic_factor.factors.grammar import FactorParser
from agentic_factor.utils.finance import (
    winsorize,
    cs_zscore,
    calc_sharpe_ratio,
    calc_max_drawdown,
)


class TestOperators:
    @pytest.fixture
    def sample_series(self):
        return pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)

    def test_ts_mean(self, sample_series):
        result = Operators.ts_mean(sample_series, window=3)
        assert result.iloc[2] == 2.0
        assert result.iloc[-1] == 9.0
        assert not result.iloc[2:].isna().any()

    def test_ts_sum(self, sample_series):
        result = Operators.ts_sum(sample_series, window=3)
        assert result.iloc[2] == 6.0
        assert result.iloc[-1] == 27.0
        assert not result.iloc[2:].isna().any()

    def test_cs_rank(self, sample_series):
        result = Operators.cs_rank(sample_series)
        expected = sample_series.rank(pct=True)
        pd.testing.assert_series_equal(result, expected)

    def test_cs_zscore(self, sample_series):
        result = Operators.cs_zscore(sample_series)
        expected = (sample_series - sample_series.mean()) / sample_series.std()
        pd.testing.assert_series_equal(result, expected)


class TestFactorParser:
    def setup_method(self):
        self.parser = FactorParser(max_depth=3)

    def test_valid_expression(self):
        expr = "Cs_Rank(volume)"
        is_valid, msg = self.parser.validate(expr)
        assert is_valid
        assert msg == "OK"

    def test_valid_nested_expression(self):
        expr = "Cs_Zscore(Ts_Mean(volume, 20))"
        is_valid, msg = self.parser.validate(expr)
        assert is_valid

    def test_invalid_operator(self):
        expr = "UnknownOperator(volume)"
        is_valid, msg = self.parser.validate(expr)
        assert not is_valid
        assert "Unknown operator" in msg

    def test_invalid_feature(self):
        expr = "Cs_Rank(unknown_feature)"
        is_valid, msg = self.parser.validate(expr)
        assert not is_valid
        assert "Unknown feature" in msg

    def test_depth_exceeded(self):
        expr = "Cs_Rank(Cs_Zscore(Cs_Rank(Cs_Zscore(volume))))"
        is_valid, msg = self.parser.validate(expr)
        assert not is_valid
        assert "depth" in msg.lower()


class TestFinanceUtils:
    def test_winsorize(self):
        series = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 100])
        result = winsorize(series, lower=0.1, upper=0.9)
        assert result.max() < 100
        assert result.min() > 1

    def test_cs_zscore(self):
        series = pd.Series([1, 2, 3, 4, 5], dtype=float)
        result = cs_zscore(series)
        assert abs(result.mean()) < 1e-10
        assert abs(result.std() - 1.0) < 1e-10

    def test_calc_sharpe_ratio(self):
        returns = pd.Series([0.01, 0.02, -0.01, 0.03, 0.01] * 50)
        sharpe = calc_sharpe_ratio(returns)
        assert isinstance(sharpe, float)
        assert sharpe > 0

    def test_calc_max_drawdown(self):
        returns = pd.Series([-0.1, -0.1, -0.1, 0.05, 0.1])
        max_dd = calc_max_drawdown(returns)
        assert max_dd < 0
        assert max_dd >= -1


class TestDataProcessor:
    def test_clean_stock_data(self):
        from agentic_factor.data.preprocess import DataProcessor

        processor = DataProcessor(min_listing_days=10)

        dates = pd.date_range("2023-01-01", periods=20)
        stocks = ["A", "B", "C"]

        data = []
        for date in dates:
            for stock in stocks:
                data.append(
                    {
                        "date": date,
                        "stock_code": stock,
                        "ret": np.random.randn() * 0.02,
                        "close": 10 + np.random.randn(),
                        "volume": 1000000,
                        "name": stock,
                    }
                )

        df = pd.DataFrame(data)

        cleaned = processor.clean_stock_data(df)

        assert len(cleaned) > 0
        assert "ret" in cleaned.columns
