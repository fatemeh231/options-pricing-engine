# -*- coding: utf-8 -*-
"""
Created on Thu Dec  3 13:59:52 2026

@author: fatemeh
"""
import streamlit as st
from src.black_scholes import black_scholes_call, black_scholes_put

st.header("1️⃣ Black-Scholes Analytical Pricing")
st.markdown("Calculate the exact theoretical price of European options using the Nobel Prize-winning closed-form formula.")

S = st.session_state['spot']
r = st.session_state['r']
sigma = st.session_state['sigma']

col1, col2 = st.columns(2)
with col1:
    K = st.number_input("Strike Price (K)", value=float(S), step=1.0, format="%.2f")
with col2:
    days = st.number_input("Days to Expiration", value=30, step=1)
    T = days / 365.0

# Calculate prices
call_price = black_scholes_call(S, K, T, r, sigma)
put_price = black_scholes_put(S, K, T, r, sigma)

# Display metrics
c1, c2 = st.columns(2)
c1.metric("🟢 Call Option Price", f"${call_price:.2f}")
c2.metric("🔴 Put Option Price", f"${put_price:.2f}")

st.info(f"Parameters used: S=${S:.2f}, K=${K:.2f}, T={T:.4f} years, r={r:.2%}, σ={sigma:.2%}")