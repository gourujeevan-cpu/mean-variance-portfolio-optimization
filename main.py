"""Run the mean-variance portfolio optimization workflow."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.data_loader import DEFAULT_TICKERS, download_adjusted_prices, get_lookback_start, normalize_tickers
from src.optimizer import efficient_frontier, maximize_sharpe_ratio, minimize_volatility, simulate_random_portfolios
from src.plots import (
    plot_correlation_heatmap,
    plot_cumulative_returns,
    plot_efficient_frontier,
    plot_normalized_prices,
)
from src.portfolio_metrics import (
    annualized_covariance,
    annualized_expected_returns,
    calculate_daily_returns,
    correlation_matrix,
    equal_weight_series,
    metric_row,
    portfolio_performance,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Mean-variance portfolio optimization using Yahoo Finance stock price data."
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=DEFAULT_TICKERS,
        help="Ticker symbols, separated by spaces or commas. Default: JPM GS MS BAC AAPL MSFT NVDA AMZN",
    )
    parser.add_argument(
        "--years",
        type=int,
        default=25,
        help="Historical lookback window in years when --start is not provided. Default: 25.",
    )
    parser.add_argument("--start", default=None, help="Start date in YYYY-MM-DD format.")
    parser.add_argument("--end", default=None, help="Optional end date in YYYY-MM-DD format.")
    parser.add_argument(
        "--risk-free-rate",
        type=float,
        default=0.04,
        help="Annual risk-free rate as a decimal. Default: 0.04.",
    )
    parser.add_argument(
        "--simulations",
        type=int,
        default=20_000,
        help="Number of random portfolios to simulate. Default: 20000.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for portfolio simulation.")
    parser.add_argument(
        "--output-dir",
        default=".",
        help="Project output directory. Default: current project folder.",
    )
    return parser.parse_args()


def _percentage(value: float) -> str:
    return f"{value:.2%}"


def _build_weights_table(portfolios: dict[str, pd.Series]) -> pd.DataFrame:
    weights = pd.DataFrame(portfolios).T
    weights.index.name = "portfolio"
    return weights


def run_analysis(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    data_dir = output_dir / "data" / "processed"
    figures_dir = output_dir / "reports" / "figures"
    data_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    tickers = normalize_tickers(args.tickers)
    start_date = args.start or get_lookback_start(args.years, args.end)

    prices = download_adjusted_prices(tickers=tickers, start=start_date, end=args.end)
    daily_returns = calculate_daily_returns(prices)
    expected_returns = annualized_expected_returns(daily_returns)
    covariance = annualized_covariance(daily_returns)
    correlations = correlation_matrix(daily_returns)

    simulated = simulate_random_portfolios(
        expected_returns,
        covariance,
        risk_free_rate=args.risk_free_rate,
        num_portfolios=args.simulations,
        seed=args.seed,
    )
    min_volatility = minimize_volatility(expected_returns, covariance)
    max_sharpe = maximize_sharpe_ratio(expected_returns, covariance, args.risk_free_rate)

    equal_weights = equal_weight_series(expected_returns.index.to_list())
    equal_weight = {
        "weights": equal_weights,
        **portfolio_performance(equal_weights, expected_returns, covariance, args.risk_free_rate),
    }

    frontier = efficient_frontier(expected_returns, covariance)

    metrics = pd.DataFrame(
        [
            metric_row("Equal Weight", equal_weights, expected_returns, covariance, args.risk_free_rate),
            metric_row("Minimum Volatility", min_volatility["weights"], expected_returns, covariance, args.risk_free_rate),
            metric_row("Maximum Sharpe", max_sharpe["weights"], expected_returns, covariance, args.risk_free_rate),
        ]
    )
    weights = _build_weights_table(
        {
            "Equal Weight": equal_weights,
            "Minimum Volatility": min_volatility["weights"],
            "Maximum Sharpe": max_sharpe["weights"],
        }
    )

    prices.to_csv(data_dir / "adjusted_close_prices.csv")
    daily_returns.to_csv(data_dir / "daily_returns.csv")
    expected_returns.to_frame("annualized_expected_return").to_csv(data_dir / "annualized_expected_returns.csv")
    covariance.to_csv(data_dir / "annualized_covariance_matrix.csv")
    correlations.to_csv(data_dir / "correlation_matrix.csv")
    simulated.to_csv(data_dir / "simulated_portfolios.csv", index=False)
    frontier.to_csv(data_dir / "efficient_frontier.csv", index=False)
    metrics.to_csv(data_dir / "portfolio_metrics.csv", index=False)
    weights.to_csv(data_dir / "portfolio_weights.csv")

    plot_normalized_prices(prices, figures_dir / "normalized_prices.png")
    plot_cumulative_returns(daily_returns, figures_dir / "cumulative_returns.png")
    plot_correlation_heatmap(correlations, figures_dir / "correlation_heatmap.png")
    plot_efficient_frontier(
        simulated,
        frontier,
        max_sharpe,
        min_volatility,
        equal_weight,
        figures_dir / "efficient_frontier.png",
    )

    period_start = prices.index.min().date()
    period_end = prices.index.max().date()

    print("\nMean-Variance Portfolio Optimization")
    print(f"Tickers: {', '.join(expected_returns.index)}")
    print(f"Analysis period: {period_start} to {period_end}")
    print(f"Risk-free rate: {_percentage(args.risk_free_rate)}")
    print("\nPortfolio metrics:")
    print(
        metrics.to_string(
            index=False,
            formatters={
                "expected_return": _percentage,
                "volatility": _percentage,
                "sharpe_ratio": lambda value: f"{value:.2f}",
            },
        )
    )
    print("\nPortfolio weights:")
    print(weights.to_string(float_format=_percentage))
    print(f"\nSaved processed data to: {data_dir}")
    print(f"Saved figures to: {figures_dir}\n")


if __name__ == "__main__":
    run_analysis(parse_args())

