# data_fetcher.py
# ─────────────────────────────────────────────────────────────
# PURPOSE: Download stock data and engineer all features.
#
# WHY yfinance?
#   - Free, no API key needed
#   - Covers NYSE, NASDAQ, BSE, NSE
#   - Returns clean OHLCV DataFrames directly
#
# Technical Indicators computed:
#   MA20, MA50, MA200     → trend direction
#   RSI                   → momentum / overbought / oversold
#   MACD                  → momentum crossover signals
#   Bollinger Bands       → volatility / mean reversion
#   ATR                   → average true range (volatility)
#   Daily / Cumulative Return → performance tracking
# ─────────────────────────────────────────────────────────────
import logging
import numpy as np 
import pandas as pd
import yfinance as yf
from ta.momentum  import RSIIndicator
from ta.trend     import MACD, EMAIndicator
from ta.volatility import BollingerBands, AverageTrueRange
from config import (
    STOCKS, DATA_PERIOD, DATA_INTERVAL,
    MA_SHORT, MA_LONG, RSI_PERIOD,
    MACD_FAST, MACD_SLOW, MACD_SIGNAL,
    BOLLINGER_WIN, ATR_PERIOD, DATA_DIR
)
from database import DatabaseManager
import os

log = logging.getLogger(__name__)


def download_stock(ticker: str, period: str = DATA_PERIOD) -> pd.DataFrame:
    """
    Download historical OHLCV data from Yahoo Finance.

    Returns DataFrame with columns:
    Open, High, Low, Close, Adj Close, Volume
    Index: DatetimeIndex
    """
    try:
        log.info(f"Downloading {ticker} ({period})...")
        df = yf.download(
            ticker,
            period   = period,
            interval = DATA_INTERVAL,
            auto_adjust = False,
            progress    = False,
        )
        if df.empty:
            log.warning(f"{ticker}: no data returned")
            return pd.DataFrame()

        # Flatten multi-level columns if present
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df.index.name = "Date"
        df = df.reset_index()
        log.info(f"{ticker}: {len(df)} rows downloaded")
        return df

    except Exception as e:
        log.error(f"Download failed for {ticker}: {e}")
        return pd.DataFrame()


def add_technical_indicators(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """
    Compute all technical indicators and add as new columns.

    WHY each indicator:
    ─ MA20/50/200 → short/medium/long trend direction
    ─ RSI        → 0-100 momentum; >70 overbought, <30 oversold
    ─ MACD       → momentum crossover buy/sell signals
    ─ Bollinger  → price channels for mean reversion trading
    ─ ATR        → daily volatility in price units
    """
    if df.empty or len(df) < 60:
        return df

    df = df.copy()
    close = df["Close"].squeeze()
    high  = df["High"].squeeze()
    low   = df["Low"].squeeze()

    # ── Moving Averages ───────────────────────────────────────
    df["ma_20"]  = close.rolling(window=MA_SHORT).mean().round(4)
    df["ma_50"]  = close.rolling(window=MA_LONG).mean().round(4)
    df["ma_200"] = close.rolling(window=200).mean().round(4)

    # ── RSI ───────────────────────────────────────────────────
    rsi_ind      = RSIIndicator(close=close, window=RSI_PERIOD)
    df["rsi"]    = rsi_ind.rsi().round(2)

    # ── MACD ──────────────────────────────────────────────────
    macd_ind        = MACD(
        close       = close,
        window_fast = MACD_FAST,
        window_slow = MACD_SLOW,
        window_sign = MACD_SIGNAL,
    )
    df["macd"]        = macd_ind.macd().round(4)
    df["macd_signal"] = macd_ind.macd_signal().round(4)
    df["macd_hist"]   = macd_ind.macd_diff().round(4)

    # ── Bollinger Bands ───────────────────────────────────────
    bb              = BollingerBands(close=close, window=BOLLINGER_WIN)
    df["bb_upper"]  = bb.bollinger_hband().round(4)
    df["bb_middle"] = bb.bollinger_mavg().round(4)
    df["bb_lower"]  = bb.bollinger_lband().round(4)

    # ── ATR (Average True Range) ──────────────────────────────
    atr        = AverageTrueRange(high=high, low=low, close=close, window=ATR_PERIOD)
    df["atr"]  = atr.average_true_range().round(4)

    # ── Returns ───────────────────────────────────────────────
    df["daily_return"] = (close.pct_change() * 100).round(4)  # % daily change
    df["cum_return"]   = (
        (close / close.iloc[0] - 1) * 100
    ).round(4)  # % return since start

    # ── Rename columns for DB ─────────────────────────────────
    df = df.rename(columns={
        "Date"     : "date",
        "Open"     : "open_price",
        "High"     : "high_price",
        "Low"      : "low_price",
        "Close"    : "close_price",
        "Adj Close": "adj_close",
        "Volume"   : "volume",
    })
    df["ticker"] = ticker

    # Drop rows with NaN (first ~200 rows need MA warmup)
    df = df.dropna(subset=["ma_20", "rsi"])
    df["date"] = pd.to_datetime(df["date"]).dt.date

    log.info(f"{ticker}: {len(df)} rows after indicator computation")
    return df


def compute_trading_signals(df: pd.DataFrame, ticker: str) -> list:
    """
    Detect key technical events:
    - Golden Cross : MA20 crosses above MA50 → BUY signal
    - Death Cross  : MA20 crosses below MA50 → SELL signal
    - RSI Oversold : RSI drops below 30 → BUY signal
    - RSI Overbought: RSI rises above 70 → SELL signal
    - MACD Crossover: MACD crosses signal line
    """
    signals = []
    if df.empty or len(df) < 10:
        return signals

    latest = df.iloc[-1]
    prev   = df.iloc[-2] if len(df) > 1 else latest
    date   = latest["date"]

    # Golden / Death Cross
    if prev["ma_20"] <= prev["ma_50"] and latest["ma_20"] > latest["ma_50"]:
        signals.append({
            "ticker"     : ticker,
            "date"       : date,
            "signal_type": "GOLDEN_CROSS",
            "signal"     : "BUY",
            "value"      : round(float(latest["ma_20"]), 2),
            "description": f"MA20 crossed above MA50 — bullish momentum confirmed",
        })
    elif prev["ma_20"] >= prev["ma_50"] and latest["ma_20"] < latest["ma_50"]:
        signals.append({
            "ticker"     : ticker,
            "date"       : date,
            "signal_type": "DEATH_CROSS",
            "signal"     : "SELL",
            "value"      : round(float(latest["ma_20"]), 2),
            "description": f"MA20 crossed below MA50 — bearish trend beginning",
        })

    # RSI signals
    rsi = float(latest["rsi"])
    if rsi > 70:
        signals.append({
            "ticker"     : ticker,
            "date"       : date,
            "signal_type": "RSI_OVERBOUGHT",
            "signal"     : "SELL",
            "value"      : round(rsi, 2),
            "description": f"RSI={rsi:.1f} — stock is overbought, potential reversal",
        })
    elif rsi < 30:
        signals.append({
            "ticker"     : ticker,
            "date"       : date,
            "signal_type": "RSI_OVERSOLD",
            "signal"     : "BUY",
            "value"      : round(rsi, 2),
            "description": f"RSI={rsi:.1f} — stock is oversold, potential bounce",
        })

    # MACD crossover
    if (prev["macd"] <= prev["macd_signal"] and
            latest["macd"] > latest["macd_signal"]):
        signals.append({
            "ticker"     : ticker,
            "date"       : date,
            "signal_type": "MACD_BULLISH",
            "signal"     : "BUY",
            "value"      : round(float(latest["macd"]), 4),
            "description": "MACD line crossed above signal line — bullish crossover",
        })
    elif (prev["macd"] >= prev["macd_signal"] and
              latest["macd"] < latest["macd_signal"]):
        signals.append({
            "ticker"     : ticker,
            "date"       : date,
            "signal_type": "MACD_BEARISH",
            "signal"     : "SELL",
            "value"      : round(float(latest["macd"]), 4),
            "description": "MACD line crossed below signal line — bearish crossover",
        })

    return signals


def fetch_all_stocks(db: DatabaseManager) -> dict:
    """
    Download, process, and save all configured stocks.
    Returns dict of {ticker: DataFrame}.
    """
    all_data = {}

    for stock_cfg in STOCKS:
        ticker = stock_cfg["ticker"]
        try:
            # Download raw OHLCV
            raw_df = download_stock(ticker)
            if raw_df.empty:
                continue

            # Add technical indicators
            df = add_technical_indicators(raw_df, ticker)
            if df.empty:
                continue

            # Cache CSV
            csv_path = os.path.join(DATA_DIR, f"{ticker}.csv")
            df.to_csv(csv_path, index=False)

            # Save to SQLite
            db.save_prices(df, ticker)

            # Compute and save trading signals
            signals = compute_trading_signals(df, ticker)
            if signals:
                db.save_signals(signals)

            all_data[ticker] = df
            log.info(f"{ticker} processed and saved")

        except Exception as e:
            log.error(f"Failed to process {ticker}: {e}")

    return all_data


def load_from_cache(ticker: str) -> pd.DataFrame:
    """Load from CSV cache if download fails."""
    import os
    path = os.path.join(DATA_DIR, f"{ticker}.csv")
    if os.path.exists(path):
        df = pd.read_csv(path)
        df["date"] = pd.to_datetime(df["date"]).dt.date
        return df
    return pd.DataFrame()
