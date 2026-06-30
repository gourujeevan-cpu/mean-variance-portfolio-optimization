"""Random portfolio simulation and constrained mean-variance optimization."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.portfolio_metrics import portfolio_performance


def simulate_random_portfolios(
    expected_returns: pd.Series,
    covariance_matrix: pd.DataFrame,
    risk_free_rate: float = 0.04,
    num_portfolios: int = 20_000,
    seed: int = 42,
) -> pd.DataFrame:
    """Simulate long-only portfolios with weights that sum to one."""
    tickers = expected_returns.index.to_list()
    rng = np.random.default_rng(seed)
    weights = rng.dirichlet(np.ones(len(tickers)), size=num_portfolios)

    return_values = expected_returns.to_numpy(dtype=float)
    covariance_values = covariance_matrix.to_numpy(dtype=float)

    portfolio_returns = weights @ return_values
    portfolio_variances = np.einsum("ij,jk,ik->i", weights, covariance_values, weights)
    portfolio_volatility = np.sqrt(np.maximum(portfolio_variances, 0.0))
    sharpe_ratios = np.divide(
        portfolio_returns - risk_free_rate,
        portfolio_volatility,
        out=np.full_like(portfolio_returns, np.nan),
        where=portfolio_volatility > 0,
    )

    portfolios = pd.DataFrame(
        {
            "expected_return": portfolio_returns,
            "volatility": portfolio_volatility,
            "sharpe_ratio": sharpe_ratios,
        }
    )

    for column_index, ticker in enumerate(tickers):
        portfolios[f"weight_{ticker}"] = weights[:, column_index]

    return portfolios


def _check_optimization(result, label: str) -> None:
    if not result.success:
        raise RuntimeError(f"{label} optimization failed: {result.message}")


def minimize_volatility(expected_returns: pd.Series, covariance_matrix: pd.DataFrame) -> dict:
    """Find the long-only portfolio with the lowest annualized volatility."""
    from scipy.optimize import minimize

    tickers = expected_returns.index.to_list()
    number_of_assets = len(tickers)
    initial_weights = np.repeat(1 / number_of_assets, number_of_assets)
    bounds = [(0.0, 1.0)] * number_of_assets
    constraints = {"type": "eq", "fun": lambda weights: np.sum(weights) - 1}

    def objective(weights: np.ndarray) -> float:
        return portfolio_performance(weights, expected_returns, covariance_matrix)["volatility"]

    result = minimize(
        objective,
        initial_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 1000},
    )
    _check_optimization(result, "Minimum volatility")

    weights = pd.Series(result.x, index=tickers, name="Minimum Volatility")
    return {"weights": weights, **portfolio_performance(weights, expected_returns, covariance_matrix)}


def maximize_sharpe_ratio(
    expected_returns: pd.Series,
    covariance_matrix: pd.DataFrame,
    risk_free_rate: float = 0.04,
) -> dict:
    """Find the long-only portfolio with the highest Sharpe ratio."""
    from scipy.optimize import minimize

    tickers = expected_returns.index.to_list()
    number_of_assets = len(tickers)
    initial_weights = np.repeat(1 / number_of_assets, number_of_assets)
    bounds = [(0.0, 1.0)] * number_of_assets
    constraints = {"type": "eq", "fun": lambda weights: np.sum(weights) - 1}

    def objective(weights: np.ndarray) -> float:
        metrics = portfolio_performance(weights, expected_returns, covariance_matrix, risk_free_rate)
        return -metrics["sharpe_ratio"]

    result = minimize(
        objective,
        initial_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 1000},
    )
    _check_optimization(result, "Maximum Sharpe ratio")

    weights = pd.Series(result.x, index=tickers, name="Maximum Sharpe")
    return {"weights": weights, **portfolio_performance(weights, expected_returns, covariance_matrix, risk_free_rate)}


def efficient_frontier(
    expected_returns: pd.Series,
    covariance_matrix: pd.DataFrame,
    points: int = 60,
) -> pd.DataFrame:
    """Calculate efficient-frontier portfolios across target returns."""
    from scipy.optimize import minimize

    tickers = expected_returns.index.to_list()
    number_of_assets = len(tickers)
    initial_weights = np.repeat(1 / number_of_assets, number_of_assets)
    bounds = [(0.0, 1.0)] * number_of_assets
    target_returns = np.linspace(expected_returns.min(), expected_returns.max(), points)
    rows: list[dict[str, float]] = []

    def volatility(weights: np.ndarray) -> float:
        return portfolio_performance(weights, expected_returns, covariance_matrix)["volatility"]

    for target_return in target_returns:
        constraints = (
            {"type": "eq", "fun": lambda weights: np.sum(weights) - 1},
            {"type": "eq", "fun": lambda weights, target=target_return: weights @ expected_returns.to_numpy() - target},
        )
        result = minimize(
            volatility,
            initial_weights,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 1000},
        )
        if result.success:
            metrics = portfolio_performance(result.x, expected_returns, covariance_matrix)
            rows.append(
                {
                    "target_return": float(target_return),
                    "expected_return": metrics["expected_return"],
                    "volatility": metrics["volatility"],
                }
            )

    return pd.DataFrame(rows)

