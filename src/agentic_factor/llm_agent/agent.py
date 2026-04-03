from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from loguru import logger

from agentic_factor.backtest.evaluator import FactorMetrics, Gatekeeper, ICEvaluator
from agentic_factor.factors.calculator import FactorCalculator
from agentic_factor.factors.grammar import FactorParser
from agentic_factor.llm_agent.client import DeepSeekClient
from agentic_factor.llm_agent.prompts import (
    build_generation_prompt,
    build_reflection_prompt,
)


@dataclass
class FactorHypothesis:
    name: str
    expression: str
    reasoning: str
    expected_sign: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "expression": self.expression,
            "reasoning": self.reasoning,
            "expected_sign": self.expected_sign,
        }


@dataclass
class AgentMemory:
    strategy: str = "探索基于成交量的信号"
    successful_patterns: list[str] = field(default_factory=list)
    failed_patterns: list[str] = field(default_factory=list)
    factor_library: list[dict[str, Any]] = field(default_factory=list)
    iteration: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "successful_patterns": self.successful_patterns,
            "failed_patterns": self.failed_patterns,
            "factor_library": self.factor_library,
            "iteration": self.iteration,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AgentMemory":
        return cls(**data)


class FactorDiscoveryAgent:
    """LLM驱动的因子发现智能体"""

    def __init__(
        self,
        data: pd.DataFrame,
        returns: pd.Series,
        llm_client: DeepSeekClient | None = None,
        max_iterations: int = 20,
        factors_per_round: int = 5,
        max_factor_library: int = 50,
        tau_sig: float = 3.0,
        tau_econ: float = 1.0,
        tau_fail: float = 1.0,
    ):
        self.data = data
        self.returns = returns
        self.llm = llm_client or DeepSeekClient()
        self.max_iterations = max_iterations
        self.factors_per_round = factors_per_round
        self.max_factor_library = max_factor_library

        self.calculator = FactorCalculator(data)
        self.evaluator = ICEvaluator(returns)
        self.gatekeeper = Gatekeeper(tau_sig, tau_econ, tau_fail)
        self.parser = FactorParser()

        self.memory = AgentMemory()
        self.promoted_factors: list[FactorMetrics] = []

    def run(self) -> list[FactorMetrics]:
        logger.info("Starting factor discovery loop...")

        for iteration in range(self.max_iterations):
            self.memory.iteration = iteration + 1
            logger.info(f"=== Iteration {iteration + 1}/{self.max_iterations} ===")

            hypotheses = self._generate_hypotheses()

            if not hypotheses:
                logger.warning("No valid hypotheses generated, skipping iteration")
                continue

            metrics, failed_reasons = self._evaluate_hypotheses(hypotheses)

            promoted, retired, hold = self.gatekeeper.filter_factors(metrics)

            self._update_memory(promoted, retired, failed_reasons)

            for m in promoted:
                if m not in self.promoted_factors:
                    self.promoted_factors.append(m)
                    logger.success(f"Promoted: {m.name} (IC={m.ic_mean:.4f}, SR={m.sharpe:.2f})")

            if len(self.promoted_factors) >= self.max_factor_library:
                logger.info(f"Factor library reached max capacity {self.max_factor_library}")
                break

            self._reflect()

        logger.info(f"Factor discovery complete. Promoted {len(self.promoted_factors)} factors.")
        return self.promoted_factors

    def _generate_hypotheses(self) -> list[FactorHypothesis]:
        messages = build_generation_prompt(
            strategy=self.memory.strategy,
            existing_factors=self.memory.factor_library[:10],
            failed_reasons=self.memory.failed_patterns[-5:],
            n_factors=self.factors_per_round,
        )

        try:
            response = self.llm.chat(messages)
            hypotheses = self._parse_hypotheses(response)

            valid_hypotheses = []
            for h in hypotheses:
                is_valid, msg = self.parser.validate(h.expression)
                if is_valid:
                    valid_hypotheses.append(h)
                else:
                    logger.warning(f"Invalid expression '{h.expression}': {msg}")

            return valid_hypotheses
        except Exception as e:
            logger.error(f"Failed to generate hypotheses: {e}")
            return []

    def _parse_hypotheses(self, response: str) -> list[FactorHypothesis]:
        hypotheses = []

        try:
            json_str = response
            if "```json" in response:
                start = response.find("```json") + 7
                end = response.find("```", start)
                json_str = response[start:end].strip()
            elif "```" in response:
                start = response.find("```") + 3
                end = response.find("```", start)
                json_str = response[start:end].strip()

            data = json.loads(json_str)

            if isinstance(data, list):
                for item in data:
                    hypotheses.append(
                        FactorHypothesis(
                            name=item.get("Hypothesis_Name", "unnamed"),
                            expression=item.get("Formula", ""),
                            reasoning=item.get("Reasoning", ""),
                            expected_sign=item.get("Expected_Sign", 1),
                        )
                    )
            elif isinstance(data, dict):
                hypotheses.append(
                    FactorHypothesis(
                        name=data.get("Hypothesis_Name", "unnamed"),
                        expression=data.get("Formula", ""),
                        reasoning=data.get("Reasoning", ""),
                        expected_sign=data.get("Expected_Sign", 1),
                    )
                )
        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse JSON: {e}")

        return hypotheses

    def _evaluate_hypotheses(
        self,
        hypotheses: list[FactorHypothesis],
    ) -> tuple[list[FactorMetrics], list[str]]:
        metrics = []
        failed_reasons = []

        for h in hypotheses:
            try:
                factor = self.calculator.calculate(h.expression)

                if factor.isna().all():
                    failed_reasons.append(f"{h.name}: all NaN values")
                    continue

                m = self.evaluator.calculate_metrics(
                    factor=factor,
                    name=h.name,
                    expression=h.expression,
                )
                metrics.append(m)

            except Exception as e:
                failed_reasons.append(f"{h.name}: {str(e)}")
                logger.warning(f"Failed to evaluate {h.name}: {e}")

        return metrics, failed_reasons

    def _update_memory(
        self,
        promoted: list[FactorMetrics],
        retired: list[FactorMetrics],
        failed_reasons: list[str],
    ) -> None:
        for m in promoted:
            self.memory.factor_library.append(m.to_dict())

        for m in retired:
            pattern = f"t(IC)={m.ic_tstat:.2f} too low"
            if pattern not in self.memory.failed_patterns:
                self.memory.failed_patterns.append(pattern)

        for reason in failed_reasons:
            if reason not in self.memory.failed_patterns:
                self.memory.failed_patterns.append(reason)

        if len(self.memory.factor_library) > self.max_factor_library:
            self.memory.factor_library.sort(key=lambda x: x.get("ic_mean", 0), reverse=True)
            self.memory.factor_library = self.memory.factor_library[: self.max_factor_library]

    def _reflect(self) -> None:
        if self.memory.iteration % 3 != 0:
            return

        messages = build_reflection_prompt(
            prev_strategy=self.memory.strategy,
            evaluation_results=[m.to_dict() for m in self.promoted_factors[-5:]],
            decisions=[
                {"name": m.name, "decision": self.gatekeeper.evaluate(m)}
                for m in self.promoted_factors[-5:]
            ],
        )

        try:
            new_strategy = self.llm.chat(messages)
            self.memory.strategy = new_strategy[:500]
            logger.info(f"Updated strategy: {new_strategy[:200]}...")
        except Exception as e:
            logger.warning(f"Failed to reflect: {e}")

    def save_state(self, path: str | Path) -> None:
        path = Path(path)
        state = {
            "memory": self.memory.to_dict(),
            "promoted_factors": [m.to_dict() for m in self.promoted_factors],
            "timestamp": datetime.now().isoformat(),
        }

        with open(path, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, ensure_ascii=False)

        logger.info(f"Saved agent state to {path}")

    def load_state(self, path: str | Path) -> None:
        path = Path(path)

        with open(path, encoding="utf-8") as f:
            state = json.load(f)

        self.memory = AgentMemory.from_dict(state["memory"])
        self.promoted_factors = [FactorMetrics(**m) for m in state["promoted_factors"]]

        logger.info(f"Loaded agent state from {path}")
