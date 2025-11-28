# FX Time Series Modeling: EUR/USD Volatility Forecasting

A complete **end-to-end workflow** for financial time-series modeling using EUR/USD data:

### 🔧 Pipeline Steps
- **Data Collection** using Yahoo Finance  
- **Data Cleaning** (duplicates, sanity checks)  
- **EDA & Visualization** (returns, volatility, ACF/PACF)  
- **Stationarity Testing** (ADF)  
- **ARCH Effect Testing**  
- **Feature Engineering**  
- **GARCH(1,1) Volatility Modeling**  
- **Model Diagnostics & Forecasting**  

---

## 📈 Key Concepts Demonstrated

### Financial Statistics  
- Log returns  
- Rolling volatility  
- Volatility clustering  
- Heavy tails (kurtosis)  
- Weak autocorrelation in returns  
- Strong autocorrelation in squared returns  

### Econometrics  
- ADF stationarity  
- ARCH test  
- GARCH(1,1) modeling  
- Residual diagnostics  
- Volatility forecasting  

---

## ▶️ Quick Start

```bash
pip install yfinance matplotlib seaborn statsmodels arch scipy
python fx_garch_pipeline.py
