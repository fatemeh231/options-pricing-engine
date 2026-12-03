"""
Black-Scholes-Merton analytical pricing for European options.

The Black-Scholes formula gives a CLOSED-FORM solution for the fair price
of a European call or put on a non-dividend-paying asset. It is the
industry-standard benchmark and the reference point that our Monte Carlo
engine must converge to as n_paths -> infinity.

Reference textbook case (Hull, "Options, Futures, and Other Derivatives"):
    S=100, K=100, T=1, r=5%, sigma=20%
    -> Call = 10.4506, Put = 5.5735
"""
from __future__ import annotations

import math
from typing import Callable, Literal

import numpy as np
from scipy.stats import norm

OptionType = Literal["call", "put"]
PricingFn = Callable[..., float]


# ----------------------------------------------------------------------------
# Internal helpers: d1 and d2
# ----------------------------------------------------------------------------
def _d1(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """
    d1 = [ ln(S/K) + (r + 0.5 * sigma^2) * T ] / (sigma * sqrt(T))

    Intuition: d1 measures how many standard deviations the log-moneyness
    ln(S/K) is from zero, after adjusting for the risk-neutral drift of the
    asset (r + 0.5*sigma^2)*T. N(d1) is the option's Delta for a call — i.e.
    the hedge ratio: how many shares you must hold to delta-hedge one call.

    Edge cases:
        - T <= 0   : option is at expiration; we return +/- inf so N(d1)
                     collapses to 1 or 0 in the caller, giving intrinsic value.
        - sigma = 0: deterministic forward; handled explicitly by the caller.
    """
    if T <= 0 or sigma <= 0:
        # ln(S/K) > 0  -> S > K  -> d1 = +inf -> N(d1) = 1 (call is in the money)
        # ln(S/K) < 0  -> S < K  -> d1 = -inf -> N(d1) = 0
        # ln(S/K) = 0  -> S = K  -> d1 = 0    -> N(d1) = 0.5 (boundary case)
        return math.inf if S > K else (-math.inf if S < K else 0.0)
    return (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))


def _d2(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """
    d2 = d1 - sigma * sqrt(T)

    Intuition: N(d2) is the RISK-NEUTRAL probability that the option
    expires in the money (for a call). It is the factor that discounts the
    strike payment K back to today (because you only pay K if the option
    is exercised, which happens with probability N(d2)).
    """
    return _d1(S, K, T, r, sigma) - sigma * math.sqrt(T)


# ----------------------------------------------------------------------------
# Public pricing functions
# ----------------------------------------------------------------------------
def black_scholes_call(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """
    Price a European CALL via Black-Scholes-Merton.

        C = S * N(d1) - K * e^{-rT} * N(d2)

    Args:
        S:     Spot price of the underlying.
        K:     Strike price.
        T:     Time to expiration, in years (e.g. 30/365).
        r:     Risk-free rate, annualized, continuously compounded
               (e.g. 0.045 for 4.5%).
        sigma: Volatility, annualized (e.g. 0.20 for 20%).

    Returns:
        Fair call price (>= 0).
    """
    if T <= 0:
        # At expiration: option value equals its intrinsic payoff.
        return max(S - K, 0.0)
    if sigma <= 0:
        # No randomness: deterministic forward F = S * e^{rT}.
        # Call = max(S - K * e^{-rT}, 0).
        return max(S - K * math.exp(-r * T), 0.0)

    d1 = _d1(S, K, T, r, sigma)
    d2 = d1 - sigma * math.sqrt(T)
    return S * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)


def black_scholes_put(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """
    Price a European PUT via Black-Scholes-Merton.

        P = K * e^{-rT} * N(-d2) - S * N(-d1)

    Args / Returns: same as black_scholes_call but for a put.
    """
    if T <= 0:
        return max(K - S, 0.0)
    if sigma <= 0:
        return max(K * math.exp(-r * T) - S, 0.0)

    d1 = _d1(S, K, T, r, sigma)
    d2 = d1 - sigma * math.sqrt(T)
    return K * math.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def black_scholes_price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: OptionType = "call",
) -> float:
    """
    Dispatch helper: price a call or put with one function signature.

    Useful when passing a single pricing function into other modules
    (e.g. greeks.calculate_greeks_fd) — they don't need to know which.
    """
    if option_type == "call":
        return black_scholes_call(S, K, T, r, sigma)
    if option_type == "put":
        return black_scholes_put(S, K, T, r, sigma)
    raise ValueError(
        f"option_type must be 'call' or 'put', got {option_type!r}"
    ) 