"""
Data acquisition module for S&P 500 monthly and daily price data.
Downloads from Yahoo Finance and saves to CSV for reproducibility.
"""

import os
import numpy as np
import pandas as pd
import yfinance as yf
from pathlib import Path

DATA_DIR = Path(__file__).parent
TICKER = "^GSPC"


def download_monthly_sp500(
    start: str = "1989-12-01",
    end: str = "2024-08-01",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Download monthly S&P 500 OHLCV data from Yahoo Finance.

    Downloads one extra month (Dec 1989) to compute return for Jan 1990.
    Computes monthly simple returns R_t = (Close_t - Close_{t-1}) / Close_{t-1}.

    Parameters
    ----------
    start : str
        Start date string (YYYY-MM-DD). Default '1989-12-01'.
    end : str
        End date string (YYYY-MM-DD). Default '2024-08-01'.
    force_refresh : bool
        If True, re-download even if cached CSV exists.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns [close, R_t], DatetimeIndex from Jan 1990.
        T=414 rows expected.
    """
    cache_path = DATA_DIR / "sp500_monthly.csv"
    if cache_path.exists() and not force_refresh:
        df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        df.index = pd.to_datetime(df.index)
        return df

    raw = yf.download(TICKER, start=start, end=end, interval="1mo", auto_adjust=True, progress=False)
    # Flatten multi-level columns if present
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    close = raw["Close"].dropna()
    # Compute monthly simple returns
    R_t = close.pct_change().dropna()

    df = pd.DataFrame({"close": close.loc[R_t.index], "R_t": R_t})
    df.index.name = "date"

    # Compute cumulative return
    df["CR_t"] = df["R_t"].cumsum()

    df.to_csv(cache_path)
    print(f"[download] Monthly data saved: {len(df)} rows → {cache_path}")
    return df


def download_daily_sp500(
    start: str = "2009-12-30",
    end: str = "2024-08-01",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Download daily S&P 500 price data from Yahoo Finance.

    Parameters
    ----------
    start : str
        Start date string. Default '2009-12-30' (buffer for rolling computations).
    end : str
        End date string. Default '2024-08-01'.
    force_refresh : bool
        If True, re-download even if cached CSV exists.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns [close, r_t], DatetimeIndex.
        ~3650 trading days expected for Jan 2010–Jul 2024.
    """
    cache_path = DATA_DIR / "sp500_daily.csv"
    if cache_path.exists() and not force_refresh:
        df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        df.index = pd.to_datetime(df.index)
        return df

    raw = yf.download(TICKER, start=start, end=end, interval="1d", auto_adjust=True, progress=False)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    close = raw["Close"].dropna()
    r_t = close.pct_change().dropna()

    df = pd.DataFrame({"close": close.loc[r_t.index], "r_t": r_t})
    df.index.name = "date"

    df.to_csv(cache_path)
    print(f"[download] Daily data saved: {len(df)} rows → {cache_path}")
    return df


def compute_monthly_volatility(
    daily_df: pd.DataFrame,
    window: int = 21,
) -> pd.DataFrame:
    """
    Compute monthly-sampled rolling volatility from daily returns.

    For each trading day t, computes rolling population std of 21 daily returns
    (window includes current day). Then samples the last trading day of each month.

    Formula: sigma_t = sqrt(sum((r_{t-i} - r_bar)^2, i=0..20) / 20)
    where r_bar = mean of 21 returns. Denominator=20 (ddof=0 on 21 obs).

    Parameters
    ----------
    daily_df : pd.DataFrame
        DataFrame with column 'r_t' (daily returns), DatetimeIndex.
    window : int
        Rolling window size. Default 21.

    Returns
    -------
    pd.DataFrame
        Monthly-sampled DataFrame with columns [sigma_t, high_vol_flag].
        Index: last trading day of each month.
    """
    r_arr = daily_df["r_t"].values
    dates = daily_df.index

    sigma_vals = np.full(len(r_arr), np.nan)
    for i in range(window - 1, len(r_arr)):
        w = r_arr[i - window + 1 : i + 1]  # 21 values including today
        sigma_vals[i] = np.std(w, ddof=0)

    sigma_series = pd.Series(sigma_vals, index=dates, name="sigma_t")

    # Monthly sample: last trading day of each month
    sigma_monthly = sigma_series.resample("ME").last().dropna()

    df_sigma = pd.DataFrame({"sigma_t": sigma_monthly})
    df_sigma.index.name = "date"

    cache_path = DATA_DIR / "sigma_monthly.csv"
    df_sigma.to_csv(cache_path)
    print(f"[download] Monthly sigma saved: {len(df_sigma)} rows → {cache_path}")
    return df_sigma


if __name__ == "__main__":
    np.random.seed(42)
    print("Downloading monthly S&P 500 data...")
    monthly = download_monthly_sp500()
    print(f"  Monthly rows: {len(monthly)}, range: {monthly.index[0]} to {monthly.index[-1]}")

    print("Downloading daily S&P 500 data...")
    daily = download_daily_sp500()
    print(f"  Daily rows: {len(daily)}, range: {daily.index[0]} to {daily.index[-1]}")

    print("Computing monthly volatility...")
    sigma = compute_monthly_volatility(daily)
    print(f"  Sigma monthly rows: {len(sigma)}")
