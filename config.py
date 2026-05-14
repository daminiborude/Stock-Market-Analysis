# config.py  
# ─────────────────────────────────────────────────────────────
# PURPOSE: Single source of truth for ALL settings.
#
# Stocks tracked, model parameters, file paths, thresholds
# — all in one place so nothing is hardcoded elsewhere.
# ─────────────────────────────────────────────────────────────
import os 
  
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "data")
MODEL_DIR  = os.path.join(BASE_DIR, "models")
EXPORT_DIR = os.path.join(BASE_DIR, "exports")

DATABASE_PATH = os.path.join(BASE_DIR, "stock_analyser.db")
DATABASE_URL  = f"sqlite:///{DATABASE_PATH}"

# ── Stocks to Track ───────────────────────────────────────────
# Each entry: ticker symbol used by Yahoo Finance
STOCKS = [
    {"ticker": "AAPL",  "name": "Apple Inc.",       "sector": "Technology"},
    {"ticker": "GOOGL", "name": "Alphabet Inc.",     "sector": "Technology"},
    {"ticker": "MSFT",  "name": "Microsoft Corp.",   "sector": "Technology"},
    {"ticker": "AMZN",  "name": "Amazon.com Inc.",   "sector": "E-Commerce"},
    {"ticker": "TSLA",  "name": "Tesla Inc.",         "sector": "Automotive"},
    {"ticker": "META",  "name": "Meta Platforms",    "sector": "Social Media"},
    {"ticker": "NVDA",  "name": "NVIDIA Corp.",       "sector": "Semiconductors"},
    {"ticker": "JPM",   "name": "JPMorgan Chase",    "sector": "Finance"},
]

# ── Data Fetch Settings ───────────────────────────────────────
# Period options: 1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, 10y, ytd, max
DATA_PERIOD   = "2y"       # 2 years of historical data
DATA_INTERVAL = "1d"       # daily candles

# ── Feature Engineering ───────────────────────────────────────
# Technical indicator windows
MA_SHORT      = 20         # 20-day moving average
MA_LONG       = 50         # 50-day moving average
RSI_PERIOD    = 14         # RSI lookback period
MACD_FAST     = 12
MACD_SLOW     = 26
MACD_SIGNAL   = 9
BOLLINGER_WIN = 20
ATR_PERIOD    = 14

# ── ML Model Settings ─────────────────────────────────────────
SEQUENCE_LEN  = 60         # LSTM looks back 60 days to predict next day
PREDICT_DAYS  = 7          # predict next 7 days
TEST_SPLIT    = 0.20       # 20% test set
RANDOM_STATE  = 42
EPOCHS        = 50
BATCH_SIZE    = 32

# ── Signal Thresholds ─────────────────────────────────────────
# Based on predicted price change %
BUY_THRESHOLD  =  2.0      # predicted gain > 2% → BUY signal
SELL_THRESHOLD = -2.0      # predicted loss > 2% → SELL signal

# ── Flask Dashboard ───────────────────────────────────────────
FLASK_HOST  = "0.0.0.0"
FLASK_PORT  = 5000
FLASK_DEBUG = True

# ── Logging ───────────────────────────────────────────────────
LOG_LEVEL = "INFO"
LOG_FILE  = "stock_analyser.log"

# Create dirs
for d in [DATA_DIR, MODEL_DIR, EXPORT_DIR,
          os.path.join(EXPORT_DIR, "eda"),
          os.path.join(EXPORT_DIR, "model")]:
    os.makedirs(d, exist_ok=True)





