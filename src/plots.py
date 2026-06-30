"""Plotting functions for portfolio analysis outputs."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".matplotlib-cache"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd


def _save_plot(fig: plt.Figure, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_normalized_prices(prices: pd.DataFrame, output_path: Path) -> Path:
    """Plot indexed price performance, starting each ticker at 1.0."""
    normalized = prices / prices.iloc[0]

    fig, ax = plt.subplots(figsize=(11, 6))
    normalized.plot(ax=ax, linewidth=1.4)
    ax.set_title("Normalized Adjusted Close Prices")
    ax.set_xlabel("Date")
    ax.set_ylabel("Growth of $1")
    ax.grid(alpha=0.25)
    ax.legend(title="Ticker", ncol=4)
    return _save_plot(fig, output_path)


def plot_cumulative_returns(daily_returns: pd.DataFrame, output_path: Path) -> Path:
    """Plot cumulative returns for each stock."""
    cumulative_returns = (1 + daily_returns).cumprod() - 1

    fig, ax = plt.subplots(figsize=(11, 6))
    cumulative_returns.plot(ax=ax, linewidth=1.4)
    ax.set_title("Cumulative Stock Returns")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative Return")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax.grid(alpha=0.25)
    ax.legend(title="Ticker", ncol=4)
    return _save_plot(fig, output_path)


def plot_correlation_heatmap(correlations: pd.DataFrame, output_path: Path) -> Path:
    """Plot the correlation matrix as a heatmap."""
    fig, ax = plt.subplots(figsize=(8, 6))

    try:
        import seaborn as sns

        sns.heatmap(
            correlations,
            annot=True,
            fmt=".2f",
            cmap="vlag",
            vmin=-1,
            vmax=1,
            linewidths=0.5,
            ax=ax,
        )
    except ImportError:
        image = ax.imshow(correlations, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(np.arange(len(correlations.columns)), labels=correlations.columns)
        ax.set_yticks(np.arange(len(correlations.index)), labels=correlations.index)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    ax.set_title("Daily Return Correlation Matrix")
    return _save_plot(fig, output_path)


def plot_efficient_frontier(
    simulated_portfolios: pd.DataFrame,
    frontier: pd.DataFrame,
    max_sharpe: dict,
    min_volatility: dict,
    equal_weight: dict,
    output_path: Path,
) -> Path:
    """Plot simulated portfolios, the efficient frontier, and selected portfolios."""
    fig, ax = plt.subplots(figsize=(11, 7))

    scatter = ax.scatter(
        simulated_portfolios["volatility"],
        simulated_portfolios["expected_return"],
        c=simulated_portfolios["sharpe_ratio"],
        cmap="viridis",
        s=10,
        alpha=0.55,
        label="Random portfolios",
    )

    if not frontier.empty:
        frontier = frontier.sort_values("volatility")
        ax.plot(
            frontier["volatility"],
            frontier["expected_return"],
            color="black",
            linewidth=2.0,
            label="Efficient frontier",
        )

    selected = [
        ("Maximum Sharpe", max_sharpe, "*", "#d62728"),
        ("Minimum Volatility", min_volatility, "X", "#1f77b4"),
        ("Equal Weight", equal_weight, "D", "#ff7f0e"),
    ]
    for label, portfolio, marker, color in selected:
        ax.scatter(
            portfolio["volatility"],
            portfolio["expected_return"],
            marker=marker,
            s=190,
            color=color,
            edgecolor="white",
            linewidth=0.9,
            label=label,
            zorder=5,
        )

    ax.set_title("Mean-Variance Efficient Frontier")
    ax.set_xlabel("Annualized Volatility")
    ax.set_ylabel("Annualized Expected Return")
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax.grid(alpha=0.25)
    ax.legend()
    colorbar = fig.colorbar(scatter, ax=ax)
    colorbar.set_label("Sharpe Ratio")
    return _save_plot(fig, output_path)
