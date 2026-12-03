# -*- coding: utf-8 -*-
"""
Created on Thu Dec  3 13:28:49 2026

@author: fatemeh
"""
from src.data_loader import get_historical_prices, calculate_historical_volatility
from src.volatility_surface import build_vol_surface

df = get_historical_prices("AAPL", period="1mo")
print(f"Downloaded {len(df)} rows")
print(f"AAPL Volatility: {calculate_historical_volatility(df, 'AAPL'):.2%}")
print("Check data/raw/ folder for the CSV file!")

print("\nBuilding AAPL volatility surface...")
surface = build_vol_surface("AAPL", n_expirations=3)
print(f"Surface shape: {surface['Z'].shape}")
print(f"Spot price: ${surface['spot']:.2f}")
print(f"IV range: {surface['Z'].min():.2%} to {surface['Z'].max():.2%}")
df = get_historical_prices("AAPL", period="1mo", save_to_csv=True)
print(f"Downloaded {len(df)} rows")
print(f"AAPL Volatility: {calculate_historical_volatility(df, 'AAPL'):.2%}")
print("Check data/raw/ folder for the CSV file!")

print("\nBuilding AAPL volatility surface...")
surface = build_vol_surface("AAPL", n_expirations=3)
print(f"Surface shape: {surface['Z'].shape}")
print(f"Spot price: ${surface['spot']:.2f}")
print(f"IV range: {surface['Z'].min():.2%} to {surface['Z'].max():.2%}")