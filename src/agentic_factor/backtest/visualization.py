from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from loguru import logger


plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


class Visualizer:
    """可视化工具"""

    def __init__(self, output_dir: str | Path = "reports/figures"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def plot_cumulative_returns(
        self,
        returns: pd.Series,
        title: str = "累计收益曲线",
        filename: str = "cumulative_returns.png",
    ) -> Path:
        fig, ax = plt.subplots(figsize=(12, 6))

        cum_returns = (1 + returns).cumprod()
        ax.plot(cum_returns.index, cum_returns.values, linewidth=2)

        ax.axhline(y=1, color="gray", linestyle="--", alpha=0.5)

        ax.fill_between(
            cum_returns.index,
            1,
            cum_returns.values,
            where=cum_returns.values >= 1,
            alpha=0.3,
            color="green",
        )
        ax.fill_between(
            cum_returns.index,
            1,
            cum_returns.values,
            where=cum_returns.values < 1,
            alpha=0.3,
            color="red",
        )

        ax.set_title(title, fontsize=14)
        ax.set_xlabel("日期", fontsize=12)
        ax.set_ylabel("累计收益", fontsize=12)

        plt.tight_layout()

        output_path = self.output_dir / filename
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        logger.info(f"Saved cumulative returns plot to {output_path}")
        return output_path

    def plot_ic_distribution(
        self,
        ic_series: pd.Series,
        title: str = "IC分布",
        filename: str = "ic_distribution.png",
    ) -> Path:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        axes[0].hist(ic_series.dropna(), bins=50, edgecolor="black", alpha=0.7)
        axes[0].axvline(
            x=ic_series.mean(), color="red", linestyle="--", label=f"Mean: {ic_series.mean():.4f}"
        )
        axes[0].set_title("IC直方图", fontsize=12)
        axes[0].set_xlabel("IC", fontsize=10)
        axes[0].set_ylabel("频数", fontsize=10)
        axes[0].legend()

        axes[1].plot(ic_series.index, ic_series.values, linewidth=1)
        axes[1].axhline(y=0, color="gray", linestyle="--", alpha=0.5)
        axes[1].axhline(y=ic_series.mean(), color="red", linestyle="--", alpha=0.7)
        axes[1].set_title("IC时间序列", fontsize=12)
        axes[1].set_xlabel("日期", fontsize=10)
        axes[1].set_ylabel("IC", fontsize=10)

        plt.tight_layout()

        output_path = self.output_dir / filename
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        logger.info(f"Saved IC distribution plot to {output_path}")
        return output_path

    def plot_quantile_returns(
        self,
        quantile_returns: dict[int, pd.Series],
        title: str = "分位组合收益",
        filename: str = "quantile_returns.png",
    ) -> Path:
        fig, ax = plt.subplots(figsize=(10, 6))

        ann_returns = []
        for q, returns in sorted(quantile_returns.items()):
            ann_ret = (1 + returns.mean()) ** 252 - 1
            ann_returns.append({"quantile": q, "return": ann_ret})

        df = pd.DataFrame(ann_returns)

        colors = plt.cm.RdYlGn(np.linspace(0.1, 0.9, len(df)))

        bars = ax.bar(df["quantile"], df["return"], color=colors, edgecolor="black")

        ax.set_title(title, fontsize=14)
        ax.set_xlabel("分位组", fontsize=12)
        ax.set_ylabel("年化收益", fontsize=12)
        ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)

        for bar, ret in zip(bars, df["return"]):
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height,
                f"{ret:.2%}",
                ha="center",
                va="bottom" if ret >= 0 else "top",
                fontsize=10,
            )

        plt.tight_layout()

        output_path = self.output_dir / filename
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        logger.info(f"Saved quantile returns plot to {output_path}")
        return output_path

    def plot_drawdown(
        self,
        returns: pd.Series,
        title: str = "回撤曲线",
        filename: str = "drawdown.png",
    ) -> Path:
        fig, ax = plt.subplots(figsize=(12, 6))

        cum_returns = (1 + returns).cumprod()
        running_max = cum_returns.cummax()
        drawdown = (cum_returns - running_max) / running_max

        ax.fill_between(drawdown.index, 0, drawdown.values, alpha=0.5, color="red")
        ax.plot(drawdown.index, drawdown.values, linewidth=1, color="darkred")

        ax.set_title(title, fontsize=14)
        ax.set_xlabel("日期", fontsize=12)
        ax.set_ylabel("回撤", fontsize=12)
        ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)

        max_dd = drawdown.min()
        ax.annotate(
            f"最大回撤: {max_dd:.2%}",
            xy=(drawdown.idxmin(), max_dd),
            xytext=(drawdown.idxmin(), max_dd + 0.05),
            arrowprops=dict(arrowstyle="->", color="black"),
            fontsize=10,
        )

        plt.tight_layout()

        output_path = self.output_dir / filename
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        logger.info(f"Saved drawdown plot to {output_path}")
        return output_path

    def plot_factor_comparison(
        self,
        metrics_df: pd.DataFrame,
        title: str = "因子绩效对比",
        filename: str = "factor_comparison.png",
    ) -> Path:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        top_factors = metrics_df.nlargest(15, "ic_tstat")

        axes[0].barh(top_factors["name"], top_factors["sharpe"], color="steelblue")
        axes[0].set_xlabel("夏普比率", fontsize=10)
        axes[0].set_title("Top 15 因子夏普比率", fontsize=12)

        axes[1].scatter(metrics_df["ic_mean"], metrics_df["sharpe"], alpha=0.6)
        axes[1].set_xlabel("IC均值", fontsize=10)
        axes[1].set_ylabel("夏普比率", fontsize=10)
        axes[1].set_title("IC vs 夏普比率", fontsize=12)

        plt.tight_layout()

        output_path = self.output_dir / filename
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        logger.info(f"Saved factor comparison plot to {output_path}")
        return output_path
