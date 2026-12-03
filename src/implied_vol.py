from __future__ import annotations
import math
from typing import Optional, Tuple
from scipy.stats import norm

try:
    from .black_scholes import black_scholes_price, _d1
except ImportError:
    from black_scholes import black_scholes_price, _d1

def _vega_analytical(S: float, K: float, T: float, r: float, sigma: float) -> float:
    if T <= 0 or sigma <= 0:
        return 0.0
    d1 = _d1(S, K, T, r, sigma)
    return S * norm.pdf(d1) * math.sqrt(T)


def implied_volatility(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    option_type: str = "call",
    tol: float = 1e-6,
    max_iter: int = 100,
    initial_guess: float = 0.25,
) -> Tuple[Optional[float], int, bool]:

    sigma = initial_guess
    converged = False

    # --- Newton-Raphson ---
    for i in range(1, max_iter + 1):
        price = black_scholes_price(S, K, T, r, sigma, option_type)
        diff = price - market_price

        if abs(diff) < tol:
            converged = True
            return sigma, i, True

        v = _vega_analytical(S, K, T, r, sigma)
        if v < 1e-10:
            break  # flat region — Newton stalls, switch to bisection

        sigma -= diff / v
        # Keep sigma in a sane bracket during iteration
        if sigma <= 1e-6 or sigma > 5.0:
            break

    # --- Bisection fallback on [1e-6, 5.0] ---
    lo, hi = 1e-6, 5.0
    f_lo = black_scholes_price(S, K, T, r, lo, option_type) - market_price
    f_hi = black_scholes_price(S, K, T, r, hi, option_type) - market_price

    if f_lo * f_hi > 0:
        # No sign change -> market price is outside no-arbitrage bounds
        return None, max_iter, False

    for i in range(max_iter):
        mid = 0.5 * (lo + hi)
        f_mid = black_scholes_price(S, K, T, r, mid, option_type) - market_price
        if abs(f_mid) < tol:
            return mid, max_iter + i, True
        if f_lo * f_mid < 0:
            hi = mid
        else:
            lo = mid
            f_lo = f_mid

    return None, 2 * max_iter, False


def implied_volatility_vectorized(
    market_prices,
    S: float,
    strikes,
    T: float,
    r: float,
    option_type: str = "call",
) -> list:
    """
    Apply implied_volatility over an array of strikes/prices.
    Returns a list aligned with the input strikes (None where failed).
    """
    results = []
    for K, mp in zip(strikes, market_prices):
        if mp is None or (isinstance(mp, float) and math.isnan(mp)):
            results.append(None)
            continue
        iv, _, ok = implied_volatility(float(mp), S, float(K), T, r, option_type)
        results.append(iv if ok else None)
    return results