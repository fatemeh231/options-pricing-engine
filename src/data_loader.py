from __future__ import annotations
import os
from pathlib import Path
import math
from typing import Literal, Optional
import numpy as np
import pandas as pd
import yfinance as yf

ASSET_CLASS: dict[str, str] = {
    "AAPL": "equity",
    "BTC-USD": "crypto",
}

TRADING_DAYS = {"equity": 252, "crypto": 365}
def get_asset_class(ticker: str) -> str:
    """Return 'equity' or 'crypto' for a given ticker."""
    t = ticker.upper()
    if t in ASSET_CLASS:
        return ASSET_CLASS[t]
    if t.endswith(("-USD", "-USDT", "-USDC")):
        return "crypto"
    return "equity"


def get_trading_days(ticker: str) -> int:
    """Return the correct annualization factor for this ticker."""
    return TRADING_DAYS[get_asset_class(ticker)]


def get_historical_prices(
    ticker: str,
    period: str = "1y",
    interval: str = "1d",
    save_to_csv: bool = False
) -> pd.DataFrame:

    df = yf.download(ticker, period=period, interval=interval, auto_adjust=False)
    if df.empty:
        raise ValueError(
            f"No data returned for {ticker!r}. Check the ticker spelling "
            f"and your internet connection."
        )
    # yfinance returns MultiIndex columns in newer versions; flatten if needed
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if save_to_csv:
        save_data_to_csv(df, ticker, "prices")
    
    return df


def calculate_historical_volatility(
    prices: pd.DataFrame,
    ticker: str,
    price_col: str = "Close",
) -> float:
    if price_col not in prices.columns:
        raise KeyError(f"Column {price_col!r} not found. Have: {list(prices.columns)}")

    p = prices[price_col].astype(float)
    log_ret = np.log(p / p.shift(1)).dropna()

    sigma_daily = log_ret.std(ddof=1)
    days = get_trading_days(ticker)
    sigma_ann = sigma_daily * math.sqrt(days)
    return float(sigma_ann)


def get_current_price(ticker: str) -> float:
    df = yf.download(ticker, period="5d", interval="1d", auto_adjust=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if df.empty:
        raise ValueError(f"Could not fetch recent prices for {ticker!r}")
    return float(df["Close"].iloc[-1])


def get_options_chain(
    ticker: str,
    expiration: Optional[str] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    tk = yf.Ticker(ticker)
    expirations = tk.options  # tuple of "YYYY-MM-DD" strings, nearest first
    if not expirations:
        raise ValueError(f"No options found for {ticker!r} on Yahoo Finance.")

    if expiration is None:
        expiration = expirations[0]
    elif expiration not in expirations:
        raise ValueError(
            f"Expiration {expiration!r} not available. "
            f"Available: {list(expirations)}"
        )

    chain = tk.option_chain(expiration)
    return chain.calls, chain.puts, list(expirations)


def get_risk_free_rate() -> float:
    """
    Proxy for the risk-free rate: the 10-year US Treasury yield (^TNX).
    ^TNX is quoted in basis points * 10 (e.g. 42.50 means 4.25%).

    Falls back to 4.5% if the fetch fails (offline, weekend, etc.).
    """
    try:
        tnx = yf.download("^TNX", period="5d", interval="1d", auto_adjust=False)
        if isinstance(tnx.columns, pd.MultiIndex):
            tnx.columns = tnx.columns.get_level_values(0)
        if tnx.empty:
            return 0.045
        val = float(tnx["Close"].iloc[-1])
        return val / 100.0          # 42.50 -> 0.0425
    except Exception:
        return 0.045

def save_data_to_csv(df: pd.DataFrame, ticker: str, data_type: str = "prices"):
    """
    Save downloaded data to CSV for caching.
    
    Args:
        df: DataFrame to save
        ticker: e.g. "AAPL"
        data_type: "prices" or "options"
    """
    data_dir = Path(__file__).parent.parent / "data" / "raw"
    data_dir.mkdir(parents=True, exist_ok=True)
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{ticker}_{data_type}_{timestamp}.csv"
    filepath = data_dir / filename
    
    df.to_csv(filepath)
    print(f"✓ Saved data to: {filepath}")
    return filepath