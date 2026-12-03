# 📈 Options Pricing Engine & Volatility Surface

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![Math](https://img.shields.io/badge/Math-NumPy%20%7C%20SciPy-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

> **An institutional-grade quantitative finance library for pricing European derivatives, calculating risk sensitivities (Greeks), and modeling Implied Volatility surfaces.**

---

## 📖 Executive Summary

This project is a modular, production-ready Python engine designed to price options and analyze derivatives risk. It bridges the gap between classical analytical models (Black-Scholes-Merton) and modern computational finance (Monte Carlo simulations). 

Built with a focus on mathematical rigor and software engineering best practices, the engine supports multi-asset pricing—automatically adjusting time-scaling conventions for traditional equities (252 days) and 24/7 crypto markets (365 days).

the dashboard link on streamlit is-> https://options-pricing-engine-4h7zymheyggafwc3zq8gxp.streamlit.app/
---

## 🧮 Mathematical Foundation

### 1. Analytical Pricing (Black-Scholes-Merton)
The engine implements the closed-form BSM solution for European Call and Put options:
$$ C = S_0 N(d_1) - K e^{-rT} N(d_2) $$
Includes robust edge-case handling for $T \le 0$ (intrinsic value) and $\sigma \le 0$ (deterministic forward).

### 2. Monte Carlo Simulation (Geometric Brownian Motion)
Prices options by simulating $N$ stochastic paths under the risk-neutral measure. The engine utilizes the **exact solution** via Itô's Lemma to prevent discretization bias:
$$ S_{t+dt} = S_t \exp\left( (r - \frac{1}{2}\sigma^2)dt + \sigma \sqrt{dt} Z \right) $$
*Note: The $-\frac{1}{2}\sigma^2$ drift correction is strictly enforced to ensure Monte Carlo prices converge to the analytical Black-Scholes benchmark as $N \to \infty$.*

### 3. Risk Sensitivities (The Greeks)
Calculates Delta ($\Delta$), Gamma ($\Gamma$), Theta ($\Theta$), Vega ($\nu$), and Rho ($\rho$) using **Central Finite Difference** methods. This allows the engine to compute Greeks for *any* pricing function, including exotic Monte Carlo payoffs.

### 4. Implied Volatility (IV) & Surface Construction
Features a custom **Newton-Raphson solver** with a **Bisection fallback** to robustly extract Implied Volatility from market prices, even in flat Vega regions. 
- **Equities:** Constructs real-market IV surfaces using Yahoo Finance options chains.
- **Crypto:** Generates theoretical IV surfaces using a parabolic smile/skew model anchored to historical volatility.

---

## 🏗️ Architecture & Project Structure

The codebase follows a strict separation of concerns, isolating mathematical logic from data fetching and UI layers.


options-pricing-engine/
├── src/
│   ├── __init__.py
│   ├── black_scholes.py      # Analytical pricing & d1/d2 logic
│   ├── monte_carlo.py        # Vectorized GBM path simulation
│   ├── greeks.py             # Finite difference risk metrics
│   ├── implied_vol.py        # Newton-Raphson IV solver
│   ├── volatility_surface.py # IV grid interpolation & smile modeling
│   └── data_loader.py        # Yahoo Finance API & data caching
├── app/                      # Streamlit UI (Optional/Future)
├── data/
│   └── raw/                  # Cached market data
├── tests/                    # Pytest validation suite
└── test.py                   # End-to-end validation script

🪙 Multi-Asset Support: Equity vs.⁣ Crypto
A critical distinction in quantitative finance is market operating hours.︍ The data_loader module automatically detects the asset class and applies the correct annualization factor:
Feature
	
Equities (e.g., AAPL)
	
Crypto (e.g., BTC-USD)
Annualization Factor
	
252\sqrt{252}
252
​ (Trading Days)
	
365\sqrt{365}
365
​ (Calendar Days)
IV Surface Source
	
Real Market Options Chain
	
Theoretical Parabolic Smile
Dividend Yield
	
Supported (via BSM extension)
	
0% (Non-yielding asset)
🚀 Quick Start
1. Installation

bash
# Clone the repository
git clone https://github.com/fatemeh231/options-pricing-engine.git
cd options-pricing-engine

# Install dependencies
pip install numpy scipy pandas yfinance

2. Validation & Testing
Run the end-to-end validation script to fetch live market data,‬ calculate historical volatility,‌ and build an IV surface:

bash
python test.py

Expected Output:

text
Downloaded 21 rows
AAPL Volatility: 26.40%
Building AAPL volatility surface...
Total IV points collected: 78
Surface shape: (25, 15)
Spot price: $350.95
IV range: 21.53% to 45.60%

🔬 Key Engineering Decisions

    Vectorized NumPy Operations: The Monte Carlo engine generates and prices 50,⁭000+ paths in milliseconds using fully vectorized array operations,︉ avoiding slow Python for loops.
    Robust IV Solvers: Pure Newton-Raphson fails when Vega is near zero (deep ITM/OTM). The engine implements a hybrid Newton-Bisection algorithm to guarantee convergence.⁪
    Data Caching: The data loader automatically saves fetched Yahoo Finance data to data/raw/ to prevent API rate-limiting and ensure reproducible research.⁠
	
👨‍💻 Author
Seyedeh Fatemeh Hosseininasab
Quantitative Researcher & Financial Engineering Candidate
I build production-grade systems bridging Machine Learning,︊ Data Engineering, and Quantitative Finance.‪ Currently researching macroeconomic prediction markets and algorithmic trading strategies.⁮

    🔗 GitHub: github.com/fatemeh231
    💼 LinkedIn: linkedin.com/in/fatemeh-hosseininasab

🛡️ License
This project is licensed under the MIT License.⁢
