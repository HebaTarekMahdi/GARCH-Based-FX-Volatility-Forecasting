"""
FX Time Series Modeling Pipeline
================================

A full pipeline for EUR/USD (or any FX pair) time-series modeling using:

- Cleaning
- Exploratory Data Analysis
- Stationarity testing
- Feature engineering (returns, volatility)
- GARCH(1,1) volatility modeling
- Backtesting diagnostics
- Forecasting and simulation

Author: Heba Mahdi
"""

# ===============================
# 1. IMPORTS
# ===============================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import yfinance as yf
from scipy.stats import skew, kurtosis, norm

from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.diagnostic import het_arch, acorr_ljungbox

from arch import arch_model


# ===============================
# 2. DATA COLLECTION
# ===============================
def load_fx_data(symbol="EURUSD=X", period="5y", interval="1d"):
    """Download FX historical data using Yahoo Finance."""
    df = yf.download(symbol, period=period, interval=interval)
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    return df


# ===============================
# 3. DATA CLEANING
# ===============================
def clean_fx_data(df):
    """Clean FX data: remove duplicates, drop volume, validate OHLC."""
    df = df.copy()

    # Remove duplicate timestamps
    df = df[~df.index.duplicated()]

    # Drop useless Volume column
    if "Volume" in df.columns:
        df = df.drop(columns=["Volume"])

    # Basic sanity check
    df = df[(df["High"] >= df["Low"]) & (df["Low"] <= df["Close"])]

    return df


# ===============================
# 4. FEATURE ENGINEERING
# ===============================
def add_log_returns(df):
    """Add log returns and rolling volatility."""
    df["log_return"] = np.log(df["Close"] / df["Close"].shift(1))
    df["volatility_30d"] = df["log_return"].rolling(30).std()
    return df


# ===============================
# 5. EXPLORATORY DATA ANALYSIS
# ===============================
def plot_price(df):
    plt.figure(figsize=(12, 5))
    plt.plot(df["Close"])
    plt.title("Close Price")
    plt.show()


def plot_log_returns(df):
    plt.figure(figsize=(12, 5))
    plt.plot(df["log_return"])
    plt.title("Log Returns")
    plt.show()


def plot_return_distribution(df):
    data = df["log_return"].dropna()
    mu, std = data.mean(), data.std()

    plt.figure(figsize=(10, 6))
    sns.histplot(data, bins=50, stat="density", label="Returns")
    xmin, xmax = plt.xlim()
    x = np.linspace(xmin, xmax, 100)
    plt.plot(x, norm.pdf(x, mu, std), "r", label="Normal PDF")

    plt.title("Return Distribution vs Normal")
    plt.legend()
    plt.show()

    print("Mean:", mu)
    print("Std:", std)
    print("Skew:", skew(data))
    print("Kurtosis:", kurtosis(data))


def plot_volatility_clustering(df):
    plt.figure(figsize=(12, 5))
    plt.plot(df["log_return"].abs(), label="Abs Returns")
    plt.title("Volatility Clustering")
    plt.legend()
    plt.show()


def plot_acf_pacf(df):
    returns = df["log_return"].dropna()
    plot_acf(returns, lags=30)
    plt.show()
    plot_pacf(returns, lags=30)
    plt.show()

    # Squared returns (check ARCH effects)
    sq = returns ** 2
    plot_acf(sq, lags=30)
    plt.title("ACF of Squared Returns")
    plt.show()


# ===============================
# 6. STATIONARITY + ARCH TESTS
# ===============================
def test_stationarity(df):
    result = adfuller(df["log_return"].dropna())
    print("ADF Statistic:", result[0])
    print("p-value:", result[1])
    return result


def test_arch_effects(df):
    return het_arch(df["log_return"].dropna())


# ===============================
# 7. FIT GARCH(1,1)
# ===============================
def fit_garch(df):
    returns = df["log_return"].dropna()
    returns_demeaned = returns - returns.mean()

    model = arch_model(
        returns_demeaned,
        vol="Garch",
        p=1,
        q=1,
        mean="Zero",
        dist="normal"
    )

    res = model.fit(update_freq=50, disp="off")
    print(res.summary())

    return res


# ===============================
# 8. DIAGNOSTICS + FORECASTING
# ===============================
def garch_diagnostics(res):
    std_resid = res.resid / res.conditional_volatility

    print("\nLjung–Box Test (Residuals):")
    print(acorr_ljungbox(std_resid, lags=[10], return_df=True))

    print("\nLjung–Box Test (Squared Residuals):")
    print(acorr_ljungbox(std_resid**2, lags=[10], return_df=True))

    plt.figure(figsize=(12, 5))
    plt.plot(res.conditional_volatility)
    plt.title("Conditional Volatility (GARCH)")
    plt.show()


def garch_forecast(df, res):
    horizon = 1
    fore = res.forecast(horizon=horizon, reindex=False)

    var = fore.variance.values[-1, 0]
    vol = np.sqrt(var)
    print("Next-day Volatility:", vol)

    # 95% CI for returns
    z = norm.ppf(0.975)
    lo, hi = -z * vol, z * vol
    print("Predicted return 95% CI:", (lo, hi))

    # Convert to price interval
    last = df["Close"].iloc[-1]
    print("Predicted price range:",
          (last * np.exp(lo), last * np.exp(hi)))


# ===============================
# MAIN PIPELINE
# ===============================
if __name__ == "__main__":
    df = load_fx_data("EURUSD=X", period="60d", interval="1h")
    df = clean_fx_data(df)
    df = add_log_returns(df)

    # EDA
    plot_price(df)
    plot_log_returns(df)
    plot_return_distribution(df)
    plot_volatility_clustering(df)
    plot_acf_pacf(df)

    # Tests
    test_stationarity(df)
    print(test_arch_effects(df))

    # Modeling
    res = fit_garch(df)
    garch_diagnostics(res)
    garch_forecast(df, res)
