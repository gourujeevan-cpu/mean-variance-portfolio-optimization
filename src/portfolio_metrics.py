"""Portfolio return, risk, and Sharpe ratio calculations."""

from __future__ import annotations

import numpy as np
import pandas as pd


TRADING_DAYS = 252


def calculate_daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Calculate daily percentage returns from adjusted close prices."""
    returns = prices.pct_change(fill_method=None).dropna(how="all")
    return returns.dropna(how="any")


def annualized_expected_returns(daily_returns: pd.DataFrame, trading_days: int = TRADING_DAYS) -> pd.Series:
    """Annualize average daily returns using the arithmetic mean."""
    return daily_returns.mean() * trading_days


def annualized_covariance(daily_returns: pd.DataFrame, trading_days: int = TRADING_DAYS) -> pd.DataFrame:
    """Annualize the covariance matrix of daily returns."""
    return daily_returns.cov() * trading_days


def correlation_matrix(daily_returns: pd.DataFrame) -> pd.DataFrame:
    """Calculate the correlation matrix of daily returns."""
    return daily_returns.corr()


def portfolio_performance(
    weights: pd.Series | np.ndarray,
    expected_returns: pd.Series,
    covariance_matrix: pd.DataFrame,
    risk_free_rate: float = 0.04,
) -> dict[str, float]:
    """Calculate expected return, volatility, and Sharpe ratio for a portfolio."""
    weight_values = np.asarray(weights, dtype=float)
    return_values = expected_returns.to_numpy(dtype=float)
    covariance_values = covariance_matrix.to_numpy(dtype=float)

    portfolio_return = float(weight_values @ return_values)
    portfolio_variance = float(weight_values.T @ covariance_values @ weight_values)
    portfolio_volatility = float(np.sqrt(max(portfolio_variance, 0.0)))
    sharpe_ratio = (
        (portfolio_return - risk_free_rate) / portfolio_volatility
        if portfolio_volatility > 0
        else np.nan
    )

    return {
        "expected_return": portfolio_return,
        "volatility": portfolio_volatility,
        "sharpe_ratio": float(sharpe_ratio),
    }


def equal_weight_series(tickers: list[str]) -> pd.Series:
    """Create equal weights for a list of tickers."""
    if not tickers:
        raise ValueError("At least one ticker is required.")
    return pd.Series(np.repeat(1 / len(tickers), len(tickers)), index=tickers, name="Equal Weight")


def metric_row(
    name: str,
    weights: pd.Series,
    expected_returns: pd.Series,
    covariance_matrix: pd.DataFrame,
    risk_free_rate: float,
) -> dict[str, float | str]:
    """Create a tidy row of risk-return metrics for reporting."""
    metrics = portfolio_performance(weights, expected_returns, covariance_matrix, risk_free_rate)
    return {"portfolio": name, **metrics}

