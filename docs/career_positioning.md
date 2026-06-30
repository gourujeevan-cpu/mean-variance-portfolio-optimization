# Career Positioning

## CV Bullet

Built a Python-based mean-variance portfolio optimization model using 25 years of Yahoo Finance equity price data to estimate returns, volatility, covariance, and correlation across selected bank and technology stocks. Applied Modern Portfolio Theory to construct efficient frontiers, compare risk-return trade-offs, and identify maximum-Sharpe and minimum-volatility portfolios.

## LinkedIn / GitHub Summary

This project applies Modern Portfolio Theory to optimize a portfolio of U.S. finance and technology equities using Python. It downloads 25 years of adjusted stock price data, estimates annualized return and risk metrics, simulates random portfolios, solves for optimized allocations, and visualizes the efficient frontier. The analysis is designed for investment research, portfolio analytics, risk management, markets, and quant-focused roles.

## Interview Explanation

I built this project to show how historical stock price data can be used in a structured portfolio optimization process. I selected a universe of large U.S. banks and technology companies, downloaded adjusted close prices from Yahoo Finance, calculated daily returns, and annualized expected returns and covariance using 252 trading days.

The core idea is Modern Portfolio Theory: investors should evaluate portfolios based on both expected return and risk, not individual securities in isolation. I used covariance and correlation to measure diversification effects, simulated thousands of random portfolios, and then used constrained optimization to find the minimum-volatility portfolio and the maximum-Sharpe portfolio.

I also compared the optimized allocations with an equal-weight benchmark. I would be careful not to claim the optimized portfolio predicts the future, because the model depends heavily on historical return and covariance assumptions. The value of the project is that it shows the full analytics workflow: data collection, return estimation, risk modeling, optimization, visualization, and interpretation.

