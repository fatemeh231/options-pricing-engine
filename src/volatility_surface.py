from __future__ import annotations
import math
from typing import Optional
import numpy as np
import pandas as pd
try:
    from .black_scholes import black_scholes_price
    from .data_loader import (
        get_asset_class,
        get_current_price,
        get_historical_prices,
        calculate_historical_volatility,
        get_options_chain,
        get_risk_free_rate,
    )
    from .implied_vol import implied_volatility
except ImportError:
    from black_scholes import black_scholes_price
    from data_loader import (
        get_asset_class,
        get_current_price,
        get_historical_prices,
        calculate_historical_volatility,
        get_options_chain,
        get_risk_free_rate,
    )
    from implied_vol import implied_volatility
# Equity path: real market IVs
def _equity_iv_grid(
    ticker: str,
    n_expirations: int,
    spot: float,
    r: float,
) -> dict:
    """
    Pull real options chains for the first `n_expirations` expirations,
    compute IV per strike, and interpolate onto a regular grid.
    """
    _, _, expirations = get_options_chain(ticker)
    expirations = expirations[:n_expirations]

    from datetime import date
    today = date.today()

    # Collect raw (T, K, IV) points
    T_list, K_list, IV_list = [], [], []
    
    for exp in expirations:
        calls, puts, _ = get_options_chain(ticker, expiration=exp)
        exp_date = pd.Timestamp(exp).date()
        T = (exp_date - today).days / 365.0
        if T <= 0:
            continue

        # Process both calls and puts for more data points
        for df, opt_type in [(calls, "call"), (puts, "put")]:
            if df.empty:
                continue
                
            df = df.copy()
            
            df["mid"] = (df["bid"] + df["ask"]) / 2.0
            df.loc[df["mid"] <= 0, "mid"] = df["lastPrice"]
            mask = (
                (df["mid"] > 0.10) &  
                (df["impliedVolatility"] > 0.01) & 
                (df["impliedVolatility"] < 1.5)
            )
            df = df[mask]
            
            print(f"  Processing {exp} {opt_type}s: {len(df)} valid quotes")

            for _, row in df.iterrows():
                K = float(row["strike"])
                mid = float(row["mid"])
                
                # Try implied vol calculation
                iv, _, ok = implied_volatility(mid, spot, K, T, r, opt_type)
                
                # If Newton-Raphson fails but Yahoo gives IV, use Yahoo's
                if not ok or iv is None:
                    yahoo_iv = float(row["impliedVolatility"])
                    if 0.01 < yahoo_iv < 5.0:
                        iv = yahoo_iv
                        ok = True
                
                if ok and iv is not None and 0.01 < iv < 5.0:
                    T_list.append(T)
                    K_list.append(K)
                    IV_list.append(iv)

    print(f"Total IV points collected: {len(IV_list)}")

    if len(IV_list) < 5:  # Lowered threshold
        raise RuntimeError(
            f"Only {len(IV_list)} valid IV points for {ticker}. "
            "Yahoo Finance options data may be unavailable or sparse."
        )

    log_m = np.log(np.array(K_list) / spot)
    T_arr = np.array(T_list)
    IV_arr = np.array(IV_list)

    grid_T = np.linspace(T_arr.min(), T_arr.max(), 15)
    grid_m = np.linspace(log_m.min(), log_m.max(), 25)
    TT, MM = np.meshgrid(grid_T, grid_m)

    from scipy.interpolate import griddata
    Z = griddata(
        (T_arr, log_m), IV_arr, (TT, MM),
        method="linear",
    )
    Z = griddata(
        (T_arr, log_m), IV_arr, (TT, MM),
        method="nearest",
    )
    Z = np.clip(Z, 0.01, 1.50)
    strikes = spot * np.exp(grid_m)
    return {
        "X": grid_T,
        "Y": grid_m,
        "Z": Z,
        "strikes": strikes,
        "expirations": expirations,
        "spot": spot,
        "asset_class": "equity",
        "source": "market",
    }

def _crypto_theoretical_grid(
    ticker: str,
    spot: float,
    sigma_atm: float,
    r: float,
    n_strikes: int = 41,
    n_expirations: int = 12,
) -> dict:
    skew = -0.05
    smile = 0.10

    expirations_days = np.linspace(7, 365, n_expirations)
    T_grid = expirations_days / 365.0
    m_grid = np.linspace(math.log(0.6), math.log(1.6), n_strikes)
    K_grid = spot * np.exp(m_grid)

    TT, MM = np.meshgrid(T_grid, m_grid)
    Z = sigma_atm + skew * MM + smile * MM ** 2
    Z = np.clip(Z, 0.01, 3.0)

    return {
        "X": T_grid,
        "Y": m_grid,
        "Z": Z,
        "strikes": K_grid,
        "expirations": [f"{int(d)}d" for d in expirations_days],
        "spot": spot,
        "asset_class": "crypto",
        "source": "theoretical",
    }


def build_vol_surface(
    ticker: str,
    n_expirations: int = 6,
) -> dict:
    asset_class = get_asset_class(ticker)
    spot = get_current_price(ticker)
    r = get_risk_free_rate()
    if asset_class == "equity":
        return _equity_iv_grid(ticker, n_expirations, spot, r)
    else:
        hist = get_historical_prices(ticker, period="3mo")
        sigma_atm = calculate_historical_volatility(hist, ticker)
        return _crypto_theoretical_grid(ticker, spot, sigma_atm, r)
