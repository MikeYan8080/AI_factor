from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from agentic_factor.factors.grammar import FactorParser, FactorSyntaxError
from agentic_factor.factors.operators import OPERATOR_MAP
from agentic_factor.utils.finance import cs_zscore, winsorize


class FactorCalculator:
    """因子计算器"""

    def __init__(
        self,
        data: pd.DataFrame,
        max_depth: int = 3,
    ):
        self.data = data
        self.parser = FactorParser(max_depth=max_depth)
        self._validate_data()

    def _validate_data(self) -> None:
        if not isinstance(self.data.index, pd.MultiIndex):
            raise ValueError("Data must have MultiIndex (date, stock_code)")

        if self.data.index.names != ["date", "stock_code"]:
            if "date" in self.data.columns and "stock_code" in self.data.columns:
                self.data = self.data.set_index(["date", "stock_code"])
            else:
                raise ValueError("Data must have 'date' and 'stock_code' in index or columns")

    def calculate(self, expression: str) -> pd.Series:
        is_valid, msg = self.parser.validate(expression)
        if not is_valid:
            raise FactorSyntaxError(f"Invalid factor expression: {msg}")

        tree = ast.parse(expression, mode="eval") if "ast" in dir() else None
        import ast

        tree = ast.parse(expression, mode="eval")

        result = self._eval_node(tree.body)

        result = self._standardize(result)

        return result

    def _eval_node(self, node) -> pd.Series:
        import ast

        if isinstance(node, ast.Call):
            func_name = node.func.id if isinstance(node.func, ast.Name) else node.func.attr
            func = OPERATOR_MAP.get(func_name)

            if func is None:
                raise FactorSyntaxError(f"Unknown operator: {func_name}")

            args = [self._eval_node(arg) for arg in node.args]
            kwargs = {}
            for kw in node.keywords:
                if kw.arg == "window":
                    kwargs["window"] = (
                        kw.value.value if isinstance(kw.value, ast.Constant) else kw.value.n
                    )
                elif kw.arg == "period":
                    period_val = (
                        kw.value.value if isinstance(kw.value, ast.Constant) else kw.value.n
                    )
                    if period_val >= 0:
                        period_val = -period_val
                    kwargs["period"] = period_val
                elif kw.arg == "exp":
                    kwargs["exp"] = (
                        kw.value.value if isinstance(kw.value, ast.Constant) else kw.value.n
                    )

            return func(*args, **kwargs) if kwargs else func(*args)

        elif isinstance(node, ast.Name):
            if node.id in self.data.columns:
                return self.data[node.id]
            raise FactorSyntaxError(f"Unknown feature: {node.id}")

        elif isinstance(node, ast.Constant):
            return node.value

        elif isinstance(node, ast.Num):
            return node.n

        elif isinstance(node, ast.BinOp):
            left = self._eval_node(node.left)
            right = self._eval_node(node.right)

            op_map = {
                ast.Add: OPERATOR_MAP["Add"],
                ast.Sub: OPERATOR_MAP["Sub"],
                ast.Mult: OPERATOR_MAP["Mul"],
                ast.Div: OPERATOR_MAP["Div"],
            }
            op_func = op_map.get(type(node.op))
            if op_func:
                return op_func(left, right)
            raise FactorSyntaxError(f"Unknown binary operator: {type(node.op).__name__}")

        elif isinstance(node, ast.UnaryOp):
            operand = self._eval_node(node.operand)
            if isinstance(node.op, ast.USub):
                return OPERATOR_MAP["Neg"](operand)
            return operand

        raise FactorSyntaxError(f"Unsupported node type: {type(node).__name__}")

    def _standardize(self, factor: pd.Series) -> pd.Series:
        def standardize_cross_section(g):
            g = winsorize(g, lower=0.01, upper=0.99)
            return cs_zscore(g)

        if isinstance(factor.index, pd.MultiIndex):
            standardized = factor.groupby(level="date").apply(standardize_cross_section)
            return standardized.reset_index(level=0, drop=True)

        return factor

    def calculate_batch(
        self,
        expressions: list[str],
    ) -> dict[str, pd.Series]:
        results = {}
        failed = []

        for expr in expressions:
            try:
                factor = self.calculate(expr)
                if not factor.isna().all():
                    results[expr] = factor
                else:
                    failed.append((expr, "All NaN values"))
            except Exception as e:
                failed.append((expr, str(e)))

        if failed:
            logger.warning(f"Failed to calculate {len(failed)} factors")
            for expr, err in failed:
                logger.debug(f"  {expr}: {err}")

        return results


class FactorMetadata:
    """因子元数据"""

    def __init__(
        self,
        name: str,
        expression: str,
        ic_mean: float = 0.0,
        ic_std: float = 0.0,
        ic_tstat: float = 0.0,
        sharpe: float = 0.0,
        decision: str = "Hold",
        created_at: str | None = None,
    ):
        self.name = name
        self.expression = expression
        self.ic_mean = ic_mean
        self.ic_std = ic_std
        self.ic_tstat = ic_tstat
        self.sharpe = sharpe
        self.decision = decision
        self.created_at = created_at or pd.Timestamp.now().isoformat()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "expression": self.expression,
            "ic_mean": self.ic_mean,
            "ic_std": self.ic_std,
            "ic_tstat": self.ic_tstat,
            "sharpe": self.sharpe,
            "decision": self.decision,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FactorMetadata":
        return cls(**data)
