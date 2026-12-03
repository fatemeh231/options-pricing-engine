from __future__ import annotations

from typing import Callable, Dict

PricingFn = Callable[..., float]

_BUMP_S_FRAC = 0.01       # 1% relative spot bump for Delta/Gamma
_BUMP_SIGMA = 0.01        # 1 vol point (absolute) for Vega
_BUMP_R = 1e-4            # 1 basis point for Rho
_BUMP_T = 1.0 / 365.0     # 1 calendar day for Theta


def calculate_greeks_fd(
    pricing_fn: PricingFn,
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: str = "call",
) -> Dict[str, float]:
    """
    Compute the five first/second-order Greeks via finite differences.

    Args:
        pricing_fn: Callable with signature
                    (S, K, T, r, sigma, option_type) -> price.
                    Typically `black_scholes_price`, but could be a
                    Monte Carlo wrapper for exotic pricing.
        S, K, T, r, sigma: see src.black_scholes.
        option_type: 'call' or 'put'.

    Returns:
        Dict with keys and meanings:

        delta : dPrice/dS       -> $ change per $1 move in spot.
        gamma : d^2 Price/dS^2  -> change in delta per $1 move in spot
                                   (curvature / convexity).
        vega  : dPrice/dsigma   -> $ change per 1% vol move.
                                   (we scale the raw derivative by 0.01
                                   so the number matches market quotes).
        theta : -dPrice/dT      -> $ change per calendar day.
                                   (negative sign: theta is conventionally
                                   reported as value LOSS per day).
                                   (we scale by 1/365 to convert from
                                   per-year to per-day).
        rho   : dPrice/dr       -> $ change per 1% rate move.
                                   (scaled by 0.01 to match market quotes).

    Sign conventions to remember:
        - Long calls have  0 < delta < 1, gamma > 0, vega > 0, theta < 0.
        - Long puts  have -1 < delta < 0, gamma > 0, vega > 0, theta < 0.
        - Gamma and Vega are always positive for long vanilla options
          (convexity of the payoff).
    """
    hS = _BUMP_S_FRAC * S
    hsig = _BUMP_SIGMA
    hr = _BUMP_R
    hT = min(_BUMP_T, T / 2.0)

    def P(S_, T_, sig_, r_):
        return pricing_fn(S_, K, T_, r_, sig_, option_type)

    delta = (P(S + hS, T, sigma, r) - P(S - hS, T, sigma, r)) / (2 * hS)


    gamma = (
        P(S + hS, T, sigma, r) - 2 * P(S, T, sigma, r) + P(S - hS, T, sigma, r)
    ) / (hS ** 2)


    vega_raw = (P(S, T, sigma + hsig, r) - P(S, T, sigma - hsig, r)) / (2 * hsig)
    vega = vega_raw * 0.01


    theta_raw = (P(S, T + hT, sigma, r) - P(S, T - hT, sigma, r)) / (2 * hT)
    theta = -theta_raw / 365.0


    rho_raw = (P(S, T, sigma, r + hr) - P(S, T, sigma, r - hr)) / (2 * hr)
    rho = rho_raw * 0.01

    return {
        "delta": float(delta),
        "gamma": float(gamma),
        "vega": float(vega),
        "theta": float(theta),
        "rho": float(rho),
    } 