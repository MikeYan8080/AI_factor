# AGENTS.md - AI Factor Investment Framework

> **Note**: This is a foundational AGENTS.md for a greenfield project. Update as the codebase matures.

## Project Overview

**Agentic AI-based Autonomous Systematic Factor Investment Framework** - quantitative finance project using AI agents for factor investing research, backtesting, and portfolio management.

**Expected Tech Stack**: Python 3.10+, pandas/numpy/polars, backtrader/zipline, scikit-learn/pytorch, langchain/autogen, matplotlib/plotly, akshare/tushare/Wind/Bloomberg.

---

## Build / Test / Lint Commands

```bash
# Environment setup
python -m venv .venv && .\.venv\Scripts\activate  # Windows
pip install -r requirements.txt

# Run all tests
pytest

# Run a single test file
pytest tests/test_factor_engine.py

# Run a single test function
pytest tests/test_factor_engine.py::test_factor_calculation -v

# Run tests with coverage
pytest --cov=src --cov-report=html

# Linting and formatting
ruff check .
ruff format .

# Type checking
mypy src/

# Run all checks (CI)
ruff check . && ruff format --check . && mypy src/ && pytest
```

---

## Code Style Guidelines

### Python & Types
- Target Python 3.10+, use modern type hints (`list[int]` not `List[int]`)
- Always use type hints for function signatures

### Imports (standard → third-party → local, alphabetical within groups)

```python
from __future__ import annotations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from factor_engine.alpha_factors import MomentumFactor
```

### Formatting
- **Line length**: 100 characters | **Indentation**: 4 spaces
- **Quotes**: Double for strings, single for dict keys | **Formatter**: ruff format

### Naming Conventions

| Type | Convention | Example |
|------|------------|---------|
| Functions/variables | snake_case | `calculate_sharpe_ratio` |
| Classes | PascalCase | `FactorEngine` |
| Constants | UPPER_SNAKE_CASE | `MAX_POSITION_SIZE` |
| Private | single underscore | `_normalize_cross_sectional` |
| Agent classes | Agent suffix | `FactorResearchAgent` |
| Factor classes | Factor suffix | `ValueFactor` |

### Error Handling

```python
class FactorCalculationError(Exception):
    """Raised when factor calculation fails."""
    pass

# Validate inputs early, use logging (not print)
import logging
logger = logging.getLogger(__name__)
```

---

## Project Structure

```
ai_factor/
├── src/
│   ├── factor_engine/       # Factor calculation (alpha_factors.py, risk_factors.py)
│   ├── agents/              # Agentic AI (research_agent.py, execution_agent.py)
│   ├── data/                # Data loading/processing (loaders.py, processors.py)
│   ├── backtest/            # Backtesting (engine.py, analytics.py)
│   └── portfolio/           # Portfolio construction (optimizer.py, rebalancer.py)
├── tests/                   # Mirror src structure
├── configs/                 # YAML/TOML configuration
├── notebooks/               # Research notebooks
└── pyproject.toml
```

---

## Domain-Specific Conventions

### Factor Names
`{category}_{variant}` pattern: `value_book_to_market`, `momentum_12m_skip1m`, `quality_roe`

### Return Calculations
```python
log_returns = np.log(prices / prices.shift(1))  # Factor analysis
simple_returns = prices.pct_change()            # Reporting
```

### MultiIndex DataFrames
Factor data uses `(date, asset)` MultiIndex:
```python
factors.index.names = ["date", "asset"]
factors.groupby(level="date").rank(pct=True)  # Cross-sectional ops
```

### Trading Day Constants
```python
TRADING_DAYS_PER_YEAR = 252
TRADING_DAYS_PER_MONTH = 21
```

---

## Testing Guidelines

```python
import pytest
import pandas as pd
import numpy as np

class TestFactorCalculation:
    @pytest.fixture
    def sample_prices(self) -> pd.DataFrame:
        dates = pd.date_range("2023-01-01", periods=100, freq="D")
        assets = ["AAPL", "GOOGL", "MSFT"]
        index = pd.MultiIndex.from_product([dates, assets], names=["date", "asset"])
        return pd.DataFrame(np.random.randn(300, 1).cumsum() + 100, index=index)

    @pytest.mark.parametrize("lookback", [5, 10, 20])
    def test_different_lookbacks(self, sample_prices, lookback):
        result = calculate_factor(sample_prices, lookback=lookback)
        assert not result.isna().all().any()
```

---

## AI Agent Guidelines

1. **Clear agent roles**: Single responsibility per agent
2. **Tool interfaces**: Define clean tool interfaces
3. **State management**: Use Pydantic models, not raw dicts
4. **Observability**: Log agent decisions and reasoning chains

```python
from pydantic import BaseModel

class FactorResearchState(BaseModel):
    hypothesis: str
    data_requirements: list[str]
    confidence: float = 0.0
```

---

## Critical Notes for AI Agents

1. **Look-ahead bias**: NEVER use future data in backtests
2. **Survivorship bias**: Include delisted securities
3. **Transaction costs**: Always include realistic costs
4. **Financial accuracy**: Validate calculations against known formulas
5. **Data quality**: Validate/clean data before factor calculation
