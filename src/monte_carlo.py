# -*- coding: utf-8 -*-
from __future__ import annotations

import math
from typing import Tuple

import numpy as np


def simulate_gbm_paths(
    S0: float,
    mu: float,
    sigma: float,
    T: float,
    dt: float,
    n_paths: int,
    seed: int | None = 42,
) -> np.ndarray:
    """
    Simulate Geometric Brownian Motion paths using the EXACT solution.

    Under the risk-neutral measure, the asset price follows the SDE:

        dS_t = mu * S_t dt + sigma * S_t dW_t

    where W_t is a Wiener process (standard Brownian motion). The exact
    solution (via Ito's lemma on ln S) is:

        S_{t+dt} = S_t * exp( (mu - 0.5*sigma^2)*dt + sigma*sqrt(dt)*Z )

    where Z ~ N(0,1) i.i.d. across paths AND time steps.

    Why -0.5*sigma^2 ? Because the log of a GBM drifts slower than the GBM
    itself: Ito's correction converts arithmetic drift (mu) into geometric
    drift (mu - 0.5*sigma^2). Skipping this term is the #1 student mistake
    and would make MC prices systematically biased HIGH vs. Black-Scholes.

    Args:
        S0:      Initial spot price.
        mu:      Drift. Under risk-neutral pricing, mu = r (risk-free rate).
                 Under real-world P-measure, mu = expected return.
        sigma:   Volatility (annualized).
        T:       Time horizon in years.
        dt:      Time step in years (1/252 for daily equity,
                 1/365 for daily crypto).
        n_paths: Number of independent paths to simulate.
        seed:    RNG seed. None => non-reproducible. Set an int for
                 reproducibility (default 42).

    Returns:
        np.ndarray of shape (n_paths, n_steps+1).
        Column 0 is S0 (every path starts at the same spot).
        Column -1 is S_T (terminal price used for European payoff).
    """
    if dt <= 0 or dt > T:
        raise ValueError(f"dt must satisfy 0 < dt <= T; got dt={dt}, T={T}")
    if sigma < 0:
        raise ValueError("sigma cannot be negative")
    if n_paths <= 0:
        raise ValueError("n_paths must be positive")

    n_steps = int(math.ceil(T / dt))
    dt = T / n_steps

    rng = np.random.default_rng(seed)

    drift = (mu - 0.5 * sigma ** 2) * dt
    diffusion = sigma * math.sqrt(dt)

    Z = rng.standard_normal(size=(n_paths, n_steps))

    increments = np.exp(drift + diffusion * Z)


    ones = np.ones((n_paths, 1))
    paths = np.concatenate([ones, increments], axis=1).cumprod(axis=1) * S0

    return paths


def price_european_call_mc(
    paths: np.ndarray, K: float, r: float, T: float
) -> Tuple[float, float]:
    """
    Price a European CALL by averaging the discounted payoff of each path.

        payoff_i = max(S_T^{(i)} - K, 0)
        price    = e^{-rT} * mean(payoffs)
        stderr   = e^{-rT} * std(payoffs) / sqrt(n_paths)

    The discount factor e^{-rT} moves a future payoff to present value
    (continuous compounding). The standard error tells you the MC noise:
    a 95% confidence interval is  price +/- 1.96 * stderr.

    Args:
        paths: Array of shape (n_paths, n_steps+1) from simulate_gbm_paths.
        K:     Strike.
        r:     Risk-free rate for discounting.
        T:     Time to expiration for discounting.

    Returns:
        (price, standard_error) — both as Python floats.
    """
    S_T = paths[:, -1]                       # terminal prices, shape (n_paths,)
    payoffs = np.maximum(S_T - K, 0.0)       # vectorized payoff
    discount = math.exp(-r * T)

    price = discount * payoffs.mean()
    stderr = discount * payoffs.std(ddof=1) / math.sqrt(payoffs.size)
    return float(price), float(stderr)


def price_european_put_mc(
    paths: np.ndarray, K: float, r: float, T: float
) -> Tuple[float, float]:
    """
    Price a European PUT by averaging the discounted payoff of each path.

        payoff_i = max(K - S_T^{(i)}, 0)
        price    = e^{-rT} * mean(payoffs)

    Args / Returns: same structure as price_european_call_mc.
    """
    S_T = paths[:, -1]
    payoffs = np.maximum(K - S_T, 0.0)
    discount = math.exp(-r * T)

    price = discount * payoffs.mean()
    stderr = discount * payoffs.std(ddof=1) / math.sqrt(payoffs.size)
    return float(price), float(stderr) 