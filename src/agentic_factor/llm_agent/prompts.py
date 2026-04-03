from __future__ import annotations

from typing import Any

from agentic_factor.factors.operators import ALLOWED_OPERATORS, BASE_FEATURES


SYSTEM_PROMPT = """你是一位专业的量化研究员，专注于发现新的因子信号。
你的任务是生成因子表达式来预测股票未来收益。

可用基础特征:
- ret_1d: 滞后1日收益率
- mkt_ret: 市场收益率
- close_px: 收盘价
- volume: 成交量
- vol_ratio: 成交量比率(当前成交量/20日均值)
- realized_vol_20d: 20日已实现波动率(年化)
- px_to_ma: 价格/20日移动平均
- mkt_vol: 市场波动率
- vol_growth: 成交量增长率
- spread_proxy: 价差代理(1/价格)

可用算子:
时间序列算子: Ts_Mean(x, window), Ts_Sum(x, window), Ts_Std(x, window), Ts_Max(x, window), Ts_Min(x, window), Ts_Delay(x, period), Ts_Delta(x, period), Ts_Rank(x, window)
横截面算子: Cs_Rank(x), Cs_Zscore(x), Cs_Decay(x, window)
算术算子: Add(a, b), Sub(a, b), Mul(a, b), Div(a, b), Abs(x), Sign(x), Neg(x), Log(x), Power(x, exp)
逻辑算子: If(cond, a, b)

约束:
1. 表达式最大嵌套深度为3层
2. Ts_Delay的period必须为负数(不能使用未来数据)
3. 只能使用上述特征和算子
4. 每个因子必须有明确的经济逻辑

输出格式(JSON):
{
  "Reasoning": "因子的经济学解释",
  "Hypothesis_Name": "因子名称",
  "Formula": "因子表达式",
  "Expected_Sign": 1或-1
}"""


def build_generation_prompt(
    strategy: str,
    existing_factors: list[dict[str, Any]],
    failed_reasons: list[str],
    n_factors: int = 5,
) -> list[dict[str, str]]:
    user_content = f"""当前研究策略: {strategy}

已发现的因子库:
{format_existing_factors(existing_factors)}

上一轮失败原因:
{format_failed_reasons(failed_reasons)}

请生成 {n_factors} 个新因子。每个因子必须:
1. 有明确的经济学逻辑
2. 与现有因子不同
3. 避免已知的失败模式

输出JSON数组格式。"""

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def build_reflection_prompt(
    prev_strategy: str,
    evaluation_results: list[dict[str, Any]],
    decisions: list[dict[str, str]],
) -> list[dict[str, str]]:
    user_content = f"""上一轮研究策略: {prev_strategy}

本轮因子评估结果:
{format_evaluation_results(evaluation_results)}

本轮决策:
{format_decisions(decisions)}

请分析:
1. 哪些模式成功? 哪些失败?
2. 下一步应该探索什么方向?
3. 应该避免什么?

输出新的研究策略(不超过200字)。"""

    return [
        {"role": "system", "content": "你是量化研究主管，负责分析因子发现结果并调整策略。"},
        {"role": "user", "content": user_content},
    ]


def format_existing_factors(factors: list[dict[str, Any]]) -> str:
    if not factors:
        return "暂无"

    lines = []
    for f in factors[:10]:
        name = f.get("name", "unknown")
        ic = f.get("ic_mean", 0)
        sharpe = f.get("sharpe", 0)
        expr = f.get("expression", "")
        lines.append(f"- {name}: IC={ic:.4f}, Sharpe={sharpe:.2f}, {expr}")

    return "\n".join(lines)


def format_failed_reasons(reasons: list[str]) -> str:
    if not reasons:
        return "无"
    return "\n".join(f"- {r}" for r in reasons[:5])


def format_evaluation_results(results: list[dict[str, Any]]) -> str:
    if not results:
        return "无"

    lines = []
    for r in results:
        name = r.get("name", "unknown")
        ic_tstat = r.get("ic_tstat", 0)
        sharpe = r.get("sharpe", 0)
        lines.append(f"- {name}: t(IC)={ic_tstat:.2f}, Sharpe={sharpe:.2f}")

    return "\n".join(lines)


def format_decisions(decisions: list[dict[str, str]]) -> str:
    if not decisions:
        return "无"

    lines = []
    for d in decisions:
        name = d.get("name", "unknown")
        decision = d.get("decision", "unknown")
        lines.append(f"- {name}: {decision}")

    return "\n".join(lines)
