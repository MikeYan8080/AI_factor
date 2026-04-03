# Agentic AI Factor Investment Framework

基于论文《Beyond Prompting: An Autonomous Framework for Systematic Factor Investing via Agentic AI》的因子投资框架复现项目。

## 项目结构

```
agentic_factor/
├── src/agentic_factor/
│   ├── data/           # 数据加载和处理
│   ├── factors/        # 因子计算引擎
│   ├── llm_agent/      # LLM智能体因子发现
│   ├── aggregation/    # 多因子集成
│   ├── backtest/       # 回测和评估
│   └── utils/          # 工具函数
├── tests/              # 单元测试
├── scripts/            # 运行脚本
├── configs/            # 配置文件
├── notebooks/          # 研究笔记本
├── data/               # 数据存储
├── logs/               # 日志文件
└── reports/            # 报告输出
```

## 快速开始

### 1. 安装依赖

```bash
# 创建虚拟环境
python -m venv .venv
.\.venv\Scripts\activate  # Windows

# 安装依赖
pip install -e ".[dev]"
```

### 2. 配置API密钥

DeepSeek API密钥需要设置在环境变量中：

```bash
# Windows
set DASHSCOPE_API_KEY=your_api_key_here

# Linux/Mac
export DASHSCOPE_API_KEY=your_api_key_here
```

### 3. 下载数据

```bash
python scripts/download_data.py
```

### 4. 运行因子发现

```bash
python scripts/run_factor_discovery.py
```

### 5. 完整流程

```python
from agentic_factor.main import FactorInvestmentFramework

framework = FactorInvestmentFramework()
framework.load_data()
factors = framework.discover_factors(max_iterations=10)
perf, returns = framework.backtest_factors()
model = framework.train_ml_model()
framework.generate_reports(returns)
```

## 核心功能

### 因子发现引擎
- LLM驱动的自主因子生成
- AST语法解析和验证
- 自动迭代优化

### 回测框架
- IC评估和统计检验
- 多空组合构建
- 换手率和交易成本

### 多因子集成
- 线性等权组合
- LightGBM非线性模型
- 滚动训练预测

## 配置说明

编辑 `configs/config.yaml` 进行参数配置：

- 数据源和时间范围
- 股票池筛选条件
- 门控阈值
- LLM参数
- LightGBM超参数

## 数据要求

本项目使用AKShare获取A股数据，包括：
- 日度行情数据
- 股票列表
- 交易日历

## 依赖项

- Python 3.10+
- pandas, numpy, polars
- lightgbm, scikit-learn
- openai (用于DeepSeek API)
- akshare
- matplotlib, seaborn, plotly

## License

MIT
