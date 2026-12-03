# -*- coding: utf-8 -*-
"""
Created on Thu Dec  3 13:52:27 2026

@author: seyedeh fatemeh hosseininasab
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import streamlit as st
from src.data_loader import get_current_price, get_risk_free_rate, get_historical_prices, calculate_historical_volatility, get_asset_class
st.set_page_config(page_title="Options Pricing Engine", layout="wide", page_icon="📈")
st.title("📈 Monte Carlo Options Pricing Engine")
st.markdown("### Institutional-Grade Derivatives Pricing & Risk Analytics")

# --- Sidebar Configuration ---
st.sidebar.header("⚙️ Asset Configuration")
ticker = st.sidebar.selectbox("Select Asset", ["AAPL", "BTC-USD"])

# Fetch data once and cache in session state to prevent re-downloading on every click
if 'spot' not in st.session_state or st.session_state.get('ticker') != ticker:
    with st.spinner(f"Fetching live market data for {ticker}..."):
        st.session_state['spot'] = get_current_price(ticker)
        st.session_state['r'] = get_risk_free_rate()
        hist = get_historical_prices(ticker, period="1y")
        st.session_state['sigma'] = calculate_historical_volatility(hist, ticker)
        st.session_state['ticker'] = ticker
        st.session_state['asset_class'] = get_asset_class(ticker)

# Display live metrics in sidebar
st.sidebar.markdown("---")
st.sidebar.metric("Current Spot Price", f"${st.session_state['spot']:.2f}")
st.sidebar.metric("Risk-Free Rate", f"{st.session_state['r']:.2%}")
st.sidebar.metric("Historical Volatility", f"{st.session_state['sigma']:.2%}")
st.sidebar.caption(f"Asset Class: {st.session_state['asset_class'].capitalize()} (Annualization: {'365' if st.session_state['asset_class']=='crypto' else '252'} days)")
st.sidebar.markdown("---")
st.sidebar.caption("Built by Seyedeh Fatemeh Hosseininasab")
