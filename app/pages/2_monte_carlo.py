# -*- coding: utf-8 -*-
"""
Created on Thu Dec  3 14:00:39 2026

@author: fatemeh
"""
import streamlit as st
import plotly.graph_objects as go
import numpy as np
from src.monte_carlo import simulate_gbm_paths, price_european_call_mc, price_european_put_mc

st.header("2️⃣ Monte Carlo Simulation Pricing")
st.markdown("Price options by simulating thousands of random future price paths using Geometric Brownian Motion.")

S = st.session_state['spot']
r = st.session_state['r']
sigma = st.session_state['sigma']

col1, col2, col3 = st.columns(3)
with col1:
    K = st.number_input("Strike Price (K)", value=float(S), step=1.0, format="%.2f")
with col2:
    days = st.number_input("Days to Expiration", value=30, step=1)
    T = days / 365.0
with col3:
    n_paths = st.select_slider("Number of Paths", options=[1000, 5000, 10000, 50000], value=10000)

if st.button("🚀 Run Simulation", type="primary"):
    with st.spinner("Simulating paths..."):
        # Use daily steps
        dt = 1/252 if st.session_state['asset_class'] == 'equity' else 1/365
        paths = simulate_gbm_paths(S, r, sigma, T, dt, n_paths, seed=42)
        
        call_price, call_se = price_european_call_mc(paths, K, r, T)
        put_price, put_se = price_european_put_mc(paths, K, r, T)

        c1, c2 = st.columns(2)
        c1.metric("Monte Carlo Call Price", f"${call_price:.2f}", delta=f"±{call_se:.2f} (Std Error)")
        c2.metric("Monte Carlo Put Price", f"${put_price:.2f}", delta=f"±{put_se:.2f} (Std Error)")

        # Plot a sample of 50 paths
        st.subheader("Sample Simulated Price Paths")
        fig = go.Figure()
        for i in range(50):
            fig.add_trace(go.Scatter(y=paths[i], mode='lines', line=dict(width=1, color='rgba(100,100,255,0.2)'), showlegend=False))
        
        fig.update_layout(title=f"50 Random GBM Paths for {st.session_state['ticker']}", yaxis_title="Price ($)", height=400)
        st.plotly_chart(fig, use_container_width=True)