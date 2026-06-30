"""Data loading utilities for the portfolio optimization project."""

from __future__ import annotations

from datetime import date
from typing import Iterable

import pandas as pd


DEFAULT_TICKERS = ["JPM", "GS", "MS", "BAC", "AAPL", "MSFT", "NVDA", "AMZN"]


class DataDownloadError(RuntimeError):
    """Raised when price data cannot be downloaded or cleaned."""


def normalize_tickers(tickers: Iterable[str] | str) -> list[str]:
    """Return uppercase ticker symbols from a list or comma-separated string."""
    if isinstance(tickers, str):
        raw_tickers = tickers.replace(",", " ").split()
    else:
        raw_tickers = []
        for ticker in tickers:
            raw_tickers.extend(str(ticker).replace(",", " ").split())

    cleaned = [ticker.strip().upper() for ticker in raw_tickers if ticker.strip()]
    if not cleaned:
        raise ValueError("At least one ticker symbol is required.")
    return cleaned


def get_lookback_start(years: int = 25, end_date: str | date | pd.Timestamp | None = None) -> str:
    """Return an ISO date string that is `years` before the selected end date."""
    if years <= 0:
        raise ValueError("years must be positive.")

    if end_date is None:
        anchor = date.today()
    elif isinstance(end_date, str):
        anchor = date.fromisoformat(end_date)
    elif isinstance(end_date, pd.Timestamp):
        anchor = end_date.date()
    else:
        anchor = end_date

    try:
        start = anchor.replace(year=anchor.year - years)
    except ValueError:
        start = anchor.replace(year=anchor.year - years, month=2, day=28)

    return start.isoformat()


def _extract_adjusted_close(raw_data: pd.DataFrame) -> pd.DataFrame:
    """Extract adjusted close prices from yfinance output."""
    if raw_data.empty:
        raise DataDownloadError("Yahoo Finance returned an empty data set.")

    if isinstance(raw_data.columns, pd.MultiIndex):
        first_level = raw_data.columns.get_level_values(0)
        second_level = raw_data.columns.get_level_values(1)

        if "Adj Close" in first_level:
            prices = raw_data.xs("Adj Close", axis=1, level=0)
        elif "Close" in first_level:
            prices = raw_data.xs("Close", axis=1, level=0)
        elif "Adj Close" in second_level:
            prices = raw_data.xs("Adj Close", axis=1, level=1)
        elif "Close" in second_level:
            prices = raw_data.xs("Close", axis=1, level=1)
        else:
            raise DataDownloadError("Could not find adjusted close or close prices in Yahoo data.")
    else:
        if "Adj Close" in raw_data.columns:
            prices = raw_data[["Adj Close"]].copy()
        elif "Close" in raw_data.columns:
            prices = raw_data[["Close"]].copy()
        else:
            raise DataDownloadError("Could not find adjusted close or close prices in Yahoo data.")

    if isinstance(prices, pd.Series):
        prices = prices.to_frame()

    return prices


def clean_price_data(prices: pd.DataFrame, tickers: Iterable[str] | None = None) -> pd.DataFrame:
    """Sort, align, and clean price data for return calculations."""
    cleaned = prices.copy()
    cleaned.index = pd.to_datetime(cleaned.index).tz_localize(None)
    cleaned = cleaned.sort_index()
    cleaned = cleaned.dropna(how="all").ffill().dropna(how="any")

    if tickers is not None:
        ordered_tickers = [ticker for ticker in normalize_tickers(tickers) if ticker in cleaned.columns]
        cleaned = cleaned[ordered_tickers]

    if cleaned.empty:
        raise DataDownloadError("No usable price rows remain after cleaning.")

    return cleaned


def download_adjusted_prices(
    tickers: Iterable[str] | str,
    start: str,
    end: str | None = None,
) -> pd.DataFrame:
    """Download adjusted close prices from Yahoo Finance using yfinance."""
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError("Install project dependencies first: pip install -r requirements.txt") from exc

    normalized_tickers = normalize_tickers(tickers)
    raw_data = yf.download(
        normalized_tickers,
        start=start,
        end=end,
        auto_adjust=False,
        progress=False,
        group_by="column",
        threads=True,
    )

    prices = _extract_adjusted_close(raw_data)
    prices.columns = [str(column).upper() for column in prices.columns]
    return clean_price_data(prices, normalized_tickers)

