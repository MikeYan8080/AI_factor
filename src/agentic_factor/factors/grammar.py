from __future__ import annotations

import ast
from typing import Any

from loguru import logger

from agentic_factor.factors.operators import ALLOWED_OPERATORS, BASE_FEATURES, OPERATOR_MAP


class FactorSyntaxError(Exception):
    pass


class FactorParser:
    """因子表达式 AST 解析器"""

    def __init__(self, max_depth: int = 3):
        self.max_depth = max_depth
        self.operators = ALLOWED_OPERATORS
        self.features = BASE_FEATURES

    def validate(self, expression: str) -> tuple[bool, str]:
        try:
            tree = ast.parse(expression, mode="eval")
            depth = self._get_depth(tree.body)

            if depth > self.max_depth:
                return False, f"Expression depth {depth} exceeds max {self.max_depth}"

            errors = self._validate_node(tree.body)
            if errors:
                return False, "; ".join(errors)

            return True, "OK"

        except SyntaxError as e:
            return False, f"Syntax error: {e}"

    def _get_depth(self, node: ast.AST) -> int:
        if isinstance(node, ast.Call):
            child_depths = [self._get_depth(arg) for arg in node.args]
            child_depths += [self._get_depth(kw.value) for kw in node.keywords]
            return 1 + max(child_depths) if child_depths else 1
        elif isinstance(node, ast.BinOp):
            left_depth = self._get_depth(node.left)
            right_depth = self._get_depth(node.right)
            return 1 + max(left_depth, right_depth)
        elif isinstance(node, ast.UnaryOp):
            return 1 + self._get_depth(node.operand)
        else:
            return 0

    def _validate_node(self, node: ast.AST) -> list[str]:
        errors = []

        if isinstance(node, ast.Call):
            func_name = self._get_func_name(node)
            if func_name not in self.operators:
                errors.append(f"Unknown operator: {func_name}")

            for arg in node.args:
                errors.extend(self._validate_node(arg))
            for kw in node.keywords:
                errors.extend(self._validate_node(kw.value))

        elif isinstance(node, ast.Name):
            if node.id not in self.features and node.id not in self.operators:
                errors.append(f"Unknown feature/variable: {node.id}")

        elif isinstance(node, ast.BinOp):
            errors.extend(self._validate_node(node.left))
            errors.extend(self._validate_node(node.right))

        elif isinstance(node, ast.UnaryOp):
            errors.extend(self._validate_node(node.operand))

        elif isinstance(node, ast.Constant):
            pass

        elif isinstance(node, ast.Num):
            pass

        else:
            errors.append(f"Unsupported node type: {type(node).__name__}")

        return errors

    def _get_func_name(self, node: ast.Call) -> str:
        if isinstance(node.func, ast.Name):
            return node.func.id
        elif isinstance(node.func, ast.Attribute):
            return node.func.attr
        return ""

    def parse(self, expression: str) -> dict[str, Any]:
        is_valid, msg = self.validate(expression)
        if not is_valid:
            raise FactorSyntaxError(f"Invalid expression: {msg}")

        tree = ast.parse(expression, mode="eval")
        return self._compile_node(tree.body)

    def _compile_node(self, node: ast.AST) -> dict[str, Any]:
        if isinstance(node, ast.Call):
            func_name = self._get_func_name(node)
            args = [self._compile_node(arg) for arg in node.args]
            kwargs = {kw.arg: self._compile_node(kw.value) for kw in node.keywords}
            return {"op": func_name, "args": args, "kwargs": kwargs}

        elif isinstance(node, ast.Name):
            return {"feature": node.id}

        elif isinstance(node, ast.Constant):
            return {"constant": node.value}

        elif isinstance(node, ast.Num):
            return {"constant": node.n}

        elif isinstance(node, ast.BinOp):
            op_map = {
                ast.Add: "Add",
                ast.Sub: "Sub",
                ast.Mult: "Mul",
                ast.Div: "Div",
            }
            op_name = op_map.get(type(node.op), "Unknown")
            return {
                "op": op_name,
                "args": [
                    self._compile_node(node.left),
                    self._compile_node(node.right),
                ],
            }

        elif isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.USub):
                return {
                    "op": "Neg",
                    "args": [self._compile_node(node.operand)],
                }
            elif isinstance(node.op, ast.UAdd):
                return self._compile_node(node.operand)

        raise FactorSyntaxError(f"Cannot compile node: {type(node).__name__}")
