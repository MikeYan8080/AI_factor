"""
综合测试脚本 - 对照需求文档逐项验证
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def create_test_data():
    np.random.seed(42)

    dates = pd.date_range("2020-01-01", periods=500, freq="B")
    stocks = [f"STOCK{i:04d}" for i in range(100)]

    data = []
    for date in dates:
        for stock in stocks:
            data.append(
                {
                    "date": date,
                    "stock_code": stock,
                    "ret": np.random.randn() * 0.02,
                    "close_px": 10 + np.random.randn() * 2,
                    "volume": np.random.randint(100000, 10000000),
                    "vol_ratio": 1 + np.random.randn() * 0.3,
                    "realized_vol_20d": 0.2 + np.random.randn() * 0.05,
                    "px_to_ma": 1 + np.random.randn() * 0.1,
                    "vol_growth": np.random.randn() * 0.1,
                    "spread_proxy": 0.1 + np.random.randn() * 0.02,
                }
            )

    df = pd.DataFrame(data)
    df = df.set_index(["date", "stock_code"])

    returns = df["ret"].shift(-1)
    returns.name = "target_ret"

    return df, returns


def test_operators():
    from agentic_factor.factors.operators import Operators, ALLOWED_OPERATORS, BASE_FEATURES

    print("\n" + "=" * 60)
    print("测试算子库 (需求文档 2.4)")
    print("=" * 60)

    sample = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)

    results = []

    ts_ops = ["Ts_Mean", "Ts_Sum", "Ts_Std", "Ts_Max", "Ts_Min", "Ts_Delay", "Ts_Delta", "Ts_Rank"]
    for op in ts_ops:
        if op in ALLOWED_OPERATORS:
            results.append(f"  [PASS] {op}: implemented")
        else:
            results.append(f"  [FAIL] {op}: missing")

    cs_ops = ["Cs_Rank", "Cs_Zscore", "Cs_Decay"]
    for op in cs_ops:
        if op in ALLOWED_OPERATORS:
            results.append(f"  [PASS] {op}: implemented")
        else:
            results.append(f"  [FAIL] {op}: missing")

    arith_ops = ["Add", "Sub", "Mul", "Div", "Abs", "Sign", "Neg", "Log", "Power", "If"]
    for op in arith_ops:
        if op in ALLOWED_OPERATORS:
            results.append(f"  [PASS] {op}: implemented")
        else:
            results.append(f"  [FAIL] {op}: missing")

    print("\nOperator Implementation Status:")
    for r in results:
        print(r)

    ts_mean_result = Operators.ts_mean(sample, 3)
    cs_rank_result = Operators.cs_rank(sample)

    print(f"\nTs_Mean test: {ts_mean_result.values[:5]}")
    print(f"Cs_Rank test: {cs_rank_result.values[:5]}")

    n_ops = len(ALLOWED_OPERATORS)
    status = "[PASS]" if n_ops >= 15 else "[WARN]"
    print(f"\nTotal operators: {n_ops}, Status: {status}")

    return n_ops >= 15


def test_grammar_parser():
    from agentic_factor.factors.grammar import FactorParser

    print("\n" + "=" * 60)
    print("测试AST解析器 (需求文档 3.2.3)")
    print("=" * 60)

    parser = FactorParser(max_depth=3)

    test_cases = [
        ("Cs_Rank(volume)", True, "valid expression"),
        ("Cs_Zscore(Ts_Mean(volume, 20))", True, "nested expression"),
        ("Neg(Cs_Zscore(Ts_Delta(volume, 5)))", True, "triple nested"),
        ("Cs_Rank(Cs_Zscore(Cs_Rank(Cs_Zscore(volume))))", False, "depth exceeded"),
        ("UnknownOp(volume)", False, "unknown operator"),
        ("Cs_Rank(unknown_feature)", False, "unknown feature"),
    ]

    passed = 0
    for expr, should_pass, desc in test_cases:
        is_valid, msg = parser.validate(expr)
        if is_valid == should_pass:
            print(f"  [PASS] {desc}: '{expr}' -> {msg}")
            passed += 1
        else:
            print(f"  [FAIL] {desc}: '{expr}' -> expected {should_pass}, got {is_valid}")

    status = "[PASS]" if passed >= 5 else "[FAIL]"
    print(f"\nPass rate: {passed}/{len(test_cases)}, Status: {status}")

    return passed >= 5


def test_factor_calculator():
    from agentic_factor.factors.calculator import FactorCalculator

    print("\n" + "=" * 60)
    print("测试因子计算器")
    print("=" * 60)

    df, returns = create_test_data()

    calculator = FactorCalculator(df)

    expressions = [
        "Cs_Rank(volume)",
        "Cs_Zscore(Ts_Mean(close_px, 20))",
        "Neg(Cs_Rank(Ts_Delta(close_px, 5)))",
    ]

    results = []
    for expr in expressions:
        try:
            factor = calculator.calculate(expr)
            nan_pct = factor.isna().sum() / len(factor) * 100
            results.append(f"  [PASS] {expr}: NaN%={nan_pct:.1f}")
        except Exception as e:
            results.append(f"  [FAIL] {expr}: {str(e)[:30]}")

    for r in results:
        print(r)

    passed = sum(1 for r in results if "[PASS]" in r)
    status = "[PASS]" if passed >= 2 else "[FAIL]"
    print(f"\nStatus: {status}")

    return passed >= 2


def test_ic_evaluator():
    from agentic_factor.backtest.evaluator import ICEvaluator

    print("\n" + "=" * 60)
    print("测试IC评估器 (需求文档 4.1)")
    print("=" * 60)

    df, returns = create_test_data()

    from agentic_factor.factors.calculator import FactorCalculator

    calculator = FactorCalculator(df)

    factor = calculator.calculate("Cs_Rank(volume)")

    evaluator = ICEvaluator(returns)

    ic_series = evaluator.calculate_daily_ic(factor)

    print(f"  IC mean: {ic_series.mean():.4f}")
    print(f"  IC std: {ic_series.std():.4f}")
    print(f"  IC observations: {ic_series.count()}")

    metrics = evaluator.calculate_metrics(factor, "test_factor", "Cs_Rank(volume)")

    print(f"\nFactor metrics:")
    print(f"  IC t-stat: {metrics.ic_tstat:.2f}")
    print(f"  Sharpe ratio: {metrics.sharpe:.2f}")
    print(f"  Annual return: {metrics.annual_return:.2%}")
    print(f"  Max drawdown: {metrics.max_drawdown:.2%}")

    status = "[PASS]" if metrics.n_observations > 0 else "[FAIL]"
    print(f"\nStatus: {status}")

    return metrics.n_observations > 0


def test_gatekeeper():
    from agentic_factor.backtest.evaluator import Gatekeeper, FactorMetrics

    print("\n" + "=" * 60)
    print("测试门控机制 (需求文档 4.2)")
    print("=" * 60)

    gatekeeper = Gatekeeper(tau_sig=3.0, tau_econ=1.0, tau_fail=1.0)

    test_metrics = [
        FactorMetrics(
            name="promote_factor",
            expression="",
            ic_mean=0.05,
            ic_std=0.01,
            ic_tstat=5.0,
            ic_ir=5.0,
            sharpe=1.5,
            sortino=2.0,
            calmar=1.0,
            max_drawdown=-0.1,
            annual_return=0.15,
            annual_vol=0.1,
            turnover=0.5,
            n_observations=100,
        ),
        FactorMetrics(
            name="retire_factor",
            expression="",
            ic_mean=0.01,
            ic_std=0.02,
            ic_tstat=0.5,
            ic_ir=0.5,
            sharpe=0.3,
            sortino=0.4,
            calmar=0.2,
            max_drawdown=-0.3,
            annual_return=0.05,
            annual_vol=0.15,
            turnover=0.8,
            n_observations=100,
        ),
        FactorMetrics(
            name="hold_factor",
            expression="",
            ic_mean=0.03,
            ic_std=0.02,
            ic_tstat=2.0,
            ic_ir=1.5,
            sharpe=0.8,
            sortino=1.0,
            calmar=0.5,
            max_drawdown=-0.2,
            annual_return=0.1,
            annual_vol=0.12,
            turnover=0.6,
            n_observations=100,
        ),
    ]

    expected = ["Promote", "Retire", "Hold"]

    passed = 0
    for m, exp in zip(test_metrics, expected):
        decision = gatekeeper.evaluate(m)
        if decision == exp:
            print(f"  [PASS] {m.name}: {decision} (expected: {exp})")
            passed += 1
        else:
            print(f"  [FAIL] {m.name}: {decision} (expected: {exp})")

    promoted, retired, hold = gatekeeper.filter_factors(test_metrics)
    print(f"\nClassification: Promote={len(promoted)}, Retire={len(retired)}, Hold={len(hold)}")

    status = "[PASS]" if passed == 3 else "[FAIL]"
    print(f"Status: {status}")

    return passed == 3


def test_portfolio_constructor():
    from agentic_factor.backtest.portfolio import PortfolioConstructor

    print("\n" + "=" * 60)
    print("测试组合构建 (需求文档 6.1)")
    print("=" * 60)

    df, returns = create_test_data()

    from agentic_factor.factors.calculator import FactorCalculator

    calculator = FactorCalculator(df)

    signal = calculator.calculate("Cs_Rank(volume)")

    constructor = PortfolioConstructor(n_quantiles=10)

    portfolios = constructor.construct_quantile_portfolios(signal, returns)

    print(f"  Quantile portfolios: {len(portfolios)}")
    for q, ret in portfolios.items():
        if len(ret) > 0:
            ann_ret = (1 + ret.mean()) ** 252 - 1
            print(f"    Q{q}: annual return={ann_ret:.2%}, observations={len(ret)}")

    ls_returns = constructor.construct_ls_portfolio(signal, returns)

    if len(ls_returns) > 0:
        print(f"\nLong-Short portfolio:")
        print(f"  Observations: {len(ls_returns)}")
        print(f"  Annual return: {(1 + ls_returns.mean()) ** 252 - 1:.2%}")
        print(f"  Annual volatility: {ls_returns.std() * np.sqrt(252):.2%}")

    status = "[PASS]" if len(portfolios) >= 10 and len(ls_returns) > 0 else "[FAIL]"
    print(f"\nStatus: {status}")

    return len(portfolios) >= 10 and len(ls_returns) > 0


def test_backtest_engine():
    from agentic_factor.backtest.portfolio import BacktestEngine

    print("\n" + "=" * 60)
    print("测试回测引擎 (需求文档 6.3)")
    print("=" * 60)

    df, returns = create_test_data()

    from agentic_factor.factors.calculator import FactorCalculator

    calculator = FactorCalculator(df)

    signal = calculator.calculate("Cs_Rank(volume)")

    engine = BacktestEngine(n_quantiles=10, transaction_cost_bps=6.0)

    ls_returns, net_returns, stats = engine.run(signal, returns)

    print(f"  Gross Sharpe: {stats.gross_sharpe:.2f}")
    print(f"  Net Sharpe: {stats.net_sharpe:.2f}")
    print(f"  Annual return: {stats.gross_return:.2%}")
    print(f"  Max drawdown: {stats.max_drawdown:.2%}")
    print(f"  Turnover: {stats.turnover:.2f}")

    status = "[PASS]" if stats.n_trades > 0 else "[FAIL]"
    print(f"\nStatus: {status}")

    return stats.n_trades > 0


def test_linear_aggregator():
    from agentic_factor.aggregation.linear import LinearAggregator

    print("\n" + "=" * 60)
    print("测试线性组合 (需求文档 5.1)")
    print("=" * 60)

    df, returns = create_test_data()

    from agentic_factor.factors.calculator import FactorCalculator

    calculator = FactorCalculator(df)

    factors = {
        "factor1": calculator.calculate("Cs_Rank(volume)"),
        "factor2": calculator.calculate("Cs_Zscore(close_px)"),
        "factor3": calculator.calculate("Neg(Ts_Delta(close_px, 5))"),
    }

    aggregator = LinearAggregator(method="equal_weight")

    signal = aggregator.fit_transform(factors, returns)

    print(f"  Number of factors: {len(factors)}")
    print(f"  Weights: {aggregator.get_weights()}")
    print(f"  Signal mean: {signal.mean():.4f}")
    print(f"  Signal std: {signal.std():.4f}")

    status = "[PASS]" if len(signal) > 0 else "[FAIL]"
    print(f"\nStatus: {status}")

    return len(signal) > 0


def test_lightgbm_aggregator():
    from agentic_factor.aggregation.lgbm_model import LightGBMAggregator

    print("\n" + "=" * 60)
    print("测试LightGBM集成 (需求文档 5.2)")
    print("=" * 60)

    df, returns = create_test_data()

    from agentic_factor.factors.calculator import FactorCalculator

    calculator = FactorCalculator(df)

    factors = {
        "factor1": calculator.calculate("Cs_Rank(volume)"),
        "factor2": calculator.calculate("Cs_Zscore(close_px)"),
    }

    params = {
        "boosting_type": "goss",
        "num_leaves": 31,
        "max_depth": 8,
        "learning_rate": 0.05,
        "n_estimators": 50,
        "verbose": -1,
    }

    model = LightGBMAggregator(params=params)

    try:
        model.fit(factors, returns)

        importance = model.get_feature_importance()

        print(f"  Model fit: success")
        print(f"  Number of features: {len(model.feature_names)}")
        print(f"  Feature importance Top5:")
        for _, row in importance.head(5).iterrows():
            print(f"    {row['feature']}: {row['importance']}")

        predictions = model.predict(factors)
        print(f"  Prediction range: [{predictions.min():.4f}, {predictions.max():.4f}]")

        status = "[PASS]"
    except Exception as e:
        print(f"  [FAIL] Error: {str(e)[:50]}")
        status = "[FAIL]"

    print(f"\nStatus: {status}")

    return "[PASS]" in status


def test_llm_client():
    from agentic_factor.llm_agent.client import DeepSeekClient
    import os

    print("\n" + "=" * 60)
    print("测试DeepSeek客户端 (需求文档 3.2)")
    print("=" * 60)

    api_key = os.environ.get("DASHSCOPE_API_KEY")

    if not api_key:
        print("  [WARN] DASHSCOPE_API_KEY not set")
        print("  Status: [SKIP] (requires API key)")
        return None

    try:
        client = DeepSeekClient(api_key=api_key)

        messages = [
            {"role": "system", "content": "You are a quant researcher."},
            {"role": "user", "content": "Say 'test success'."},
        ]

        response = client.chat(messages, max_tokens=20)

        print(f"  API response: {response[:50]}...")
        print(f"  Status: [PASS]")
        return True
    except Exception as e:
        print(f"  [FAIL] Error: {str(e)[:50]}")
        print(f"  Status: [FAIL]")
        return False


def test_config():
    from agentic_factor.utils.config import load_config, get_config_value

    print("\n" + "=" * 60)
    print("测试配置文件")
    print("=" * 60)

    try:
        config = load_config()

        checks = [
            ("data.start_date", "2010-01-01"),
            ("gatekeeper.tau_sig", 3.0),
            ("llm_agent.max_iterations", 20),
            ("backtest.n_quantiles", 10),
        ]

        passed = 0
        for key, expected in checks:
            value = get_config_value(config, key)
            if value == expected:
                print(f"  [PASS] {key}: {value}")
                passed += 1
            else:
                print(f"  [FAIL] {key}: {value} (expected: {expected})")

        status = "[PASS]" if passed >= 3 else "[FAIL]"
        print(f"\nStatus: {status}")

        return passed >= 3
    except Exception as e:
        print(f"  [FAIL] Error: {str(e)}")
        return False


def run_all_tests():
    print("\n" + "=" * 60)
    print("Agentic AI Factor Investment Framework - Test Report")
    print(f"Test Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    tests = [
        ("Config File", test_config),
        ("Operators (Req 2.4)", test_operators),
        ("AST Parser (Req 3.2.3)", test_grammar_parser),
        ("Factor Calculator", test_factor_calculator),
        ("IC Evaluator (Req 4.1)", test_ic_evaluator),
        ("Gatekeeper (Req 4.2)", test_gatekeeper),
        ("Portfolio Constructor (Req 6.1)", test_portfolio_constructor),
        ("Backtest Engine (Req 6.3)", test_backtest_engine),
        ("Linear Aggregator (Req 5.1)", test_linear_aggregator),
        ("LightGBM (Req 5.2)", test_lightgbm_aggregator),
        ("DeepSeek Client (Req 3.2)", test_llm_client),
    ]

    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            if result is None:
                results.append((name, "[SKIP]"))
            elif result:
                results.append((name, "[PASS]"))
            else:
                results.append((name, "[FAIL]"))
        except Exception as e:
            print(f"\n  Exception: {str(e)[:50]}")
            results.append((name, "[FAIL]"))

    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)

    passed = sum(1 for _, r in results if "[PASS]" in r)
    failed = sum(1 for _, r in results if "[FAIL]" in r)
    skipped = sum(1 for _, r in results if "[SKIP]" in r)

    for name, status in results:
        print(f"  {status} {name}")

    print(f"\nTotal: Passed={passed}, Failed={failed}, Skipped={skipped}")

    if failed == 0:
        print("\nAll tests passed!")
    else:
        print(f"\n{failed} test(s) failed, please check.")

    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
