# -*- coding: utf-8 -*-
"""
Created on Thu Dec  3 14:01:06 2026

@author: fatemeh
"""
import streamlit as st
from src.black_scholes import black_scholes_price
from src.greeks import calculate_greeks_fd

st.header("3️⃣ Option Greeks (Risk Sensitivities)")
st.markdown("Measure how the option price changes with respect to underlying variables using finite differences.")

S = st.session_state['spot']
r = st.session_state['r']
sigma = st.session_state['sigma']

col1, col2 = st.columns(2)
with col1:
    K = st.number_input("Strike Price (K)", value=float(S), step=1.0, format="%.2f")
with col2:
    days = st.number_input("Days to Expiration", value=30, step=1)
    T = days / 365.0

greeks = calculate_greeks_fd(black_scholes_price, S, K, T, r, sigma, option_type="call")

# Display Greeks in a beautiful grid
cols = st.columns(5)
cols[0].metric("Delta (Δ)", f"{greeks['delta']:.4f}", help="Price change per $1 move in Spot")
cols[1].metric("Gamma (Γ)", f"{greeks['gamma']:.4f}", help="Change in Delta per $1 move in Spot")
cols[2].metric("Theta (Θ)", f"{greeks['theta']:.4f}", help="Price decay per 1 day")
cols[3].metric("Vega (ν)", f"{greeks['vega']:.4f}", help="Price change per 1% move in Volatility")
cols[4].metric("Rho (ρ)", f"{greeks['rho']:.4f}", help="Price change per 1% move in Interest Rate")