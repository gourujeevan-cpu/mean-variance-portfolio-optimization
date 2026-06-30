# Mean-Variance Portfolio Optimization for Risk-Aware Investment Decisions

This project applies Modern Portfolio Theory to a portfolio of major U.S. bank and technology stocks. It uses historical adjusted closing prices from Yahoo Finance to estimate expected returns, volatility, covariance, correlation, Sharpe ratios, and efficient-frontier portfolios.

The default analysis uses the previous 25 years of stock price data ending at the latest available Yahoo Finance date. This can be changed from the command line.

## Main Jupyter Notebook

The main project is available as an executed Jupyter notebook:

- `notebooks/portfolio_optimization.ipynb`

The notebook contains the full workflow: project objective, data download, return calculations, covariance and correlation analysis, random portfolio simulation, mean-variance optimization, efficient-frontier charting, finance-only versus mixed-portfolio comparison, limitations, and CV/interview positioning.

## Project Overview

The project builds a Python workflow for comparing three portfolio construction approaches:

- Equal-weight benchmark
- Minimum-volatility portfolio
- Maximum-Sharpe portfolio

The default universe is:

- Finance: `JPM`, `GS`, `MS`, `BAC`
- Technology: `AAPL`, `MSFT`, `NVDA`, `AMZN`

This mix makes it possible to compare a finance-heavy exposure with a broader equity portfolio that includes large technology stocks.

## Motivation

Portfolio managers and investment analysts need to understand how risk and return interact across assets. Mean-variance optimization provides a structured way to examine whether diversification can improve a portfolio's risk-return trade-off. This project shows how historical equity data can be transformed into practical portfolio analytics and visual decision support.

## Data

The data source is Yahoo Finance through the `yfinance` Python package. The workflow downloads adjusted close prices, which account for stock splits and dividends when available.

Default data window:

- Start: 25 years before the run date
- End: latest available date from Yahoo Finance
- Frequency: daily prices

Generated data files are saved to `data/processed/`.

## Methodology

The workflow follows these steps:

1. Download adjusted close prices for the selected tickers.
2. Clean and align prices across all stocks.
3. Calculate daily returns.
4. Annualize expected returns using 252 trading days.
5. Estimate the annualized covariance matrix and daily return correlation matrix.
6. Simulate random long-only portfolios.
7. Calculate each portfolio's expected return, volatility, and Sharpe ratio.
8. Solve for the minimum-volatility portfolio.
9. Solve for the maximum-Sharpe portfolio.
10. Plot the efficient frontier and compare optimized portfolios with an equal-weight benchmark.

## Portfolio Optimization Approach

Modern Portfolio Theory assumes that investors care about expected return and risk. In this project, expected return is estimated from historical average returns, while risk is measured using annualized volatility.

The optimizer uses long-only weights constrained between 0% and 100%, with portfolio weights summing to 100%. The maximum-Sharpe portfolio maximizes excess return per unit of risk, using a default annual risk-free rate of 4%. The minimum-volatility portfolio identifies the lowest-risk allocation within the selected universe.

## Results

After running the project, results are saved as CSV files:

- `data/processed/portfolio_metrics.csv`
- `data/processed/portfolio_weights.csv`
- `data/processed/correlation_matrix.csv`
- `data/processed/efficient_frontier.csv`

Charts are saved to `reports/figures/`:

- `normalized_prices.png`
- `cumulative_returns.png`
- `correlation_heatmap.png`
- `efficient_frontier.png`

The console output also prints the selected analysis period, risk-free rate, risk-return metrics, and final portfolio weights.

Latest local run:

- Analysis period: 2001-07-02 to 2026-06-30
- Risk-free rate: 4.00%
- Equal-weight portfolio: 23.28% expected return, 28.96% volatility, 0.67 Sharpe ratio
- Minimum-volatility portfolio: 20.27% expected return, 25.05% volatility, 0.65 Sharpe ratio
- Maximum-Sharpe portfolio: 33.90% expected return, 31.62% volatility, 0.95 Sharpe ratio

![Efficient frontier](reports/figures/efficient_frontier.png)

![Correlation heatmap](reports/figures/correlation_heatmap.png)

## Key Insights

This project helps answer practical portfolio questions:

- Which assets contributed most to historical return?
- Which stocks had the highest volatility?
- How correlated are large banks and technology companies?
- Did diversification reduce portfolio risk?
- How did optimized portfolios compare with a simple equal-weight benchmark?
- How sensitive are allocations to historical return and covariance estimates?

## Limitations

The results should be interpreted as historical analysis, not a forecast. Key limitations include:

- Historical returns may not predict future returns.
- Covariance and correlation relationships can change across market regimes.
- Transaction costs are not included.
- Taxes and rebalancing costs are not included.
- Liquidity constraints are ignored.
- Mean-variance optimization can be unstable when expected return estimates are noisy.
- Long-only constraints make the analysis realistic for many investors but less general than an unconstrained optimization.

## Future Improvements

Possible extensions include:

- Add rolling-window optimization.
- Compare finance-only and mixed finance/technology portfolios.
- Use market-based Treasury yield data for the risk-free rate.
- Add downside risk measures such as maximum drawdown and Value at Risk.
- Add monthly rebalancing and transaction-cost assumptions.
- Compare results with index benchmarks such as the S&P 500 or Nasdaq 100.

## How to Run

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Open the main notebook:

```bash
jupyter notebook notebooks/portfolio_optimization.ipynb
```

Run the full 25-year analysis:

```bash
python main.py
```

Run with custom tickers:

```bash
python main.py --tickers JPM GS MS BAC
```

Run with a specific date range:

```bash
python main.py --start 2001-06-30 --end 2026-06-30
```

Run with a different risk-free rate:

```bash
python main.py --risk-free-rate 0.035
```

## Repository Structure

```text
mean-variance-portfolio-optimization/
├── README.md
├── requirements.txt
├── main.py
├── docs/
│   └── career_positioning.md
├── notebooks/
│   └── portfolio_optimization.ipynb
├── src/
│   ├── data_loader.py
│   ├── portfolio_metrics.py
│   ├── optimizer.py
│   └── plots.py
├── data/
│   └── processed/
└── reports/
    └── figures/
```

## Skills Demonstrated

- Python financial data analysis
- Portfolio risk and return estimation
- Modern Portfolio Theory
- Mean-variance optimization
- Efficient-frontier visualization
- Sharpe ratio analysis
- Data cleaning and reproducible project structure
- GitHub-ready technical communication
