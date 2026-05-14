# database.py
# ─────────────────────────────────────────────────────────────
# PURPOSE: All SQL logic using SQLAlchemy ORM.
#
# Tables:
#   stocks            → master list of tracked stocks
#   daily_prices      → OHLCV + technical indicators (one row per day per stock)
#   predictions       → LSTM model output per stock
#   signals           → BUY / SELL / HOLD signals
#   portfolio_summary → aggregated performance metrics
#
# WHY SQL for stock data?
#   - Fast aggregation queries (avg return, volatility by sector)
#   - Power BI connects directly to Excel export
#   - Audit trail of predictions vs actuals
# ─────────────────────────────────────────────────────────────
import logging
import pandas as pd
from datetime import datetime
from sqlalchemy import (
    create_engine, Column, Integer, String,
    Float, DateTime, Boolean, Text, text, Date 
)
from sqlalchemy.orm import declarative_base, sessionmaker
from config import DATABASE_URL

log  = logging.getLogger(__name__)
Base = declarative_base()


# ═══════════════════════════════════════════════════════════════
#  MODELS (Tables)
# ═══════════════════════════════════════════════════════════════

class Stock(Base):
    """Master table — one row per tracked stock."""
    __tablename__ = "stocks"
    id          = Column(Integer, primary_key=True)
    ticker      = Column(String(10), unique=True, nullable=False)
    name        = Column(String(200))
    sector      = Column(String(100))
    is_active   = Column(Boolean, default=True)
    added_at    = Column(DateTime, default=datetime.utcnow)


class DailyPrice(Base):
    """
    OHLCV data + all technical indicators per stock per day.
    WHY store indicators in DB?
    → Power BI can visualise MA, RSI, MACD without re-computing.
    """
    __tablename__ = "daily_prices"
    id            = Column(Integer, primary_key=True)
    ticker        = Column(String(10), nullable=False, index=True)
    date          = Column(Date, nullable=False, index=True)
    open_price    = Column(Float)
    high_price    = Column(Float)
    low_price     = Column(Float)
    close_price   = Column(Float)
    adj_close     = Column(Float)
    volume        = Column(Float)
    # Moving Averages
    ma_20         = Column(Float)
    ma_50         = Column(Float)
    ma_200        = Column(Float)
    # Bollinger Bands
    bb_upper      = Column(Float)
    bb_middle     = Column(Float)
    bb_lower      = Column(Float)
    # Momentum indicators
    rsi           = Column(Float)
    macd          = Column(Float)
    macd_signal   = Column(Float)
    macd_hist     = Column(Float)
    # Volatility
    atr           = Column(Float)
    daily_return  = Column(Float)   # % change from previous close
    cum_return    = Column(Float)   # cumulative return from start
    created_at    = Column(DateTime, default=datetime.utcnow)


class Prediction(Base):
    """LSTM model predictions for each stock."""
    __tablename__ = "predictions"
    id              = Column(Integer, primary_key=True)
    ticker          = Column(String(10), nullable=False)
    predicted_at    = Column(DateTime, default=datetime.utcnow)
    current_price   = Column(Float)
    predicted_price = Column(Float)     # next-day predicted close
    predicted_7d    = Column(Text)      # JSON: 7-day forecast array
    price_change_pct= Column(Float)     # % predicted change
    signal          = Column(String(10))# BUY / SELL / HOLD
    confidence      = Column(Float)     # model confidence 0-1
    model_rmse      = Column(Float)
    model_mae       = Column(Float)


class TradingSignal(Base):
    """Technical-analysis-based trading signals."""
    __tablename__ = "signals"
    id          = Column(Integer, primary_key=True)
    ticker      = Column(String(10))
    date        = Column(Date)
    signal_type = Column(String(20))    # GOLDEN_CROSS, DEATH_CROSS, RSI_OVERBOUGHT, etc.
    signal      = Column(String(10))    # BUY / SELL / NEUTRAL
    value       = Column(Float)         # indicator value that triggered
    description = Column(Text)
    created_at  = Column(DateTime, default=datetime.utcnow)


# ═══════════════════════════════════════════════════════════════
#  DATABASE MANAGER
# ═══════════════════════════════════════════════════════════════

class DatabaseManager:

    def __init__(self):
        self.engine  = create_engine(DATABASE_URL, echo=False)
        Session      = sessionmaker(bind=self.engine)
        self.session = Session()

    def init_tables(self):
        Base.metadata.create_all(self.engine)
        log.info("All tables created.")

    # ── Load price data ───────────────────────────────────────
    def save_prices(self, df: pd.DataFrame, ticker: str):
        """
        Bulk-insert processed price data for one ticker.
        Replaces existing data for that ticker.
        """
        existing = pd.read_sql(
            f"SELECT date FROM daily_prices WHERE ticker='{ticker}'",
            self.engine
        )
        existing_dates = set(existing["date"].astype(str))

        new_rows = []
        for _, row in df.iterrows():
            date_str = str(row["date"])
            if date_str not in existing_dates:
                new_rows.append(row.to_dict())

        if new_rows:
            pd.DataFrame(new_rows).to_sql(
                "daily_prices", self.engine,
                if_exists="append", index=False
            )
            log.info(f"{ticker}: inserted {len(new_rows)} new rows")
        else:
            log.info(f"{ticker}: all rows already exist, skipping")

    def save_stocks(self, stocks: list):
        for s in stocks:
            exists = self.session.query(Stock).filter_by(ticker=s["ticker"]).first()
            if not exists:
                self.session.add(Stock(**s))
        self.session.commit()

    def save_prediction(self, pred: dict):
        # Delete old prediction for this ticker
        self.session.query(Prediction).filter_by(ticker=pred["ticker"]).delete()
        self.session.add(Prediction(**pred))
        self.session.commit()

    def save_signals(self, signals: list):
        for s in signals:
            self.session.add(TradingSignal(**s))
        self.session.commit()

    # ── SQL Queries (used by dashboard + Power BI) ────────────

    def get_latest_prices(self) -> list:
        """
        KEY QUERY: Latest price + daily return for each stock.
        Powers the main watchlist KPI cards.
        """
        rows = self.session.execute(text("""
            SELECT
                d.ticker,
                s.name,
                s.sector,
                d.close_price,
                d.daily_return,
                d.volume,
                d.rsi,
                d.ma_20,
                d.ma_50,
                d.date
            FROM daily_prices d
            JOIN stocks s ON d.ticker = s.ticker
            WHERE d.date = (
                SELECT MAX(date) FROM daily_prices WHERE ticker = d.ticker
            )
            ORDER BY d.daily_return DESC
        """)).fetchall()
        return [dict(r._mapping) for r in rows]

    def get_price_history(self, ticker: str, days: int = 180) -> list:
        """Fetch last N days price history for one stock."""
        rows = self.session.execute(text(f"""
            SELECT date, close_price, volume, ma_20, ma_50,
                   rsi, macd, bb_upper, bb_lower, daily_return
            FROM daily_prices
            WHERE ticker = '{ticker}'
            ORDER BY date DESC
            LIMIT {days}
        """)).fetchall()
        return [dict(r._mapping) for r in rows]

    def get_sector_performance(self) -> list:
        """
        Aggregate returns by sector.
        WHY: Shows which sectors are leading vs lagging.
        """
        rows = self.session.execute(text("""
            SELECT
                s.sector,
                COUNT(DISTINCT d.ticker)              AS stock_count,
                ROUND(AVG(d.daily_return), 4)         AS avg_daily_return,
                ROUND(AVG(d.rsi), 2)                  AS avg_rsi,
                ROUND(AVG(d.close_price), 2)          AS avg_price
            FROM daily_prices d
            JOIN stocks s ON d.ticker = s.ticker
            WHERE d.date = (
                SELECT MAX(date) FROM daily_prices WHERE ticker = d.ticker
            )
            GROUP BY s.sector
            ORDER BY avg_daily_return DESC
        """)).fetchall()
        return [dict(r._mapping) for r in rows]

    def get_volatility_ranking(self) -> list:
        """
        Rank stocks by 30-day volatility (std dev of daily returns).
        Higher volatility = higher risk.
        """
        rows = self.session.execute(text("""
            SELECT
                ticker,
                ROUND(AVG(daily_return), 4)           AS avg_return,
                COUNT(*)                               AS trading_days,
                ROUND(MIN(close_price), 2)             AS price_low,
                ROUND(MAX(close_price), 2)             AS price_high
            FROM daily_prices
            WHERE date >= DATE('now', '-30 days')
            GROUP BY ticker
            ORDER BY avg_return DESC
        """)).fetchall()
        return [dict(r._mapping) for r in rows]

    def get_rsi_signals(self) -> list:
        """
        RSI-based overbought / oversold signals.
        RSI > 70 = overbought (potential SELL)
        RSI < 30 = oversold  (potential BUY)
        """
        rows = self.session.execute(text("""
            SELECT
                d.ticker,
                s.name,
                d.rsi,
                d.close_price,
                d.daily_return,
                CASE
                    WHEN d.rsi > 70 THEN 'OVERBOUGHT'
                    WHEN d.rsi < 30 THEN 'OVERSOLD'
                    ELSE 'NEUTRAL'
                END AS rsi_signal,
                d.date
            FROM daily_prices d
            JOIN stocks s ON d.ticker = s.ticker
            WHERE d.date = (
                SELECT MAX(date) FROM daily_prices WHERE ticker = d.ticker
            )
            ORDER BY d.rsi DESC
        """)).fetchall()
        return [dict(r._mapping) for r in rows]

    def get_moving_average_signals(self) -> list:
        """
        Golden Cross (MA20 > MA50) → bullish
        Death Cross  (MA20 < MA50) → bearish
        """
        rows = self.session.execute(text("""
            SELECT
                d.ticker,
                s.name,
                d.ma_20,
                d.ma_50,
                d.close_price,
                CASE
                    WHEN d.ma_20 > d.ma_50 THEN 'BULLISH'
                    WHEN d.ma_20 < d.ma_50 THEN 'BEARISH'
                    ELSE 'NEUTRAL'
                END AS ma_signal,
                ROUND((d.ma_20 - d.ma_50) / d.ma_50 * 100, 2) AS ma_spread_pct
            FROM daily_prices d
            JOIN stocks s ON d.ticker = s.ticker
            WHERE d.date = (
                SELECT MAX(date) FROM daily_prices WHERE ticker = d.ticker
            )
        """)).fetchall()
        return [dict(r._mapping) for r in rows]

    def get_predictions_summary(self) -> list:
        """All predictions with signal and confidence."""
        rows = self.session.execute(text("""
            SELECT ticker, current_price, predicted_price,
                   price_change_pct, signal, confidence,
                   model_rmse, predicted_at
            FROM predictions
            ORDER BY ABS(price_change_pct) DESC
        """)).fetchall()
        return [dict(r._mapping) for r in rows]

    def get_correlation_data(self) -> pd.DataFrame:
        """Return daily returns matrix for correlation analysis."""
        df = pd.read_sql(
            "SELECT ticker, date, daily_return FROM daily_prices ORDER BY date",
            self.engine
        )
        pivot = df.pivot(index="date", columns="ticker", values="daily_return")
        return pivot.dropna()

    # ── Excel export for Power BI ─────────────────────────────
    def export_to_excel(self, filepath: str):
        """
        Export all key tables to Excel.
        Power BI connects to this file for dashboard building.
        Each sheet = one dataset.
        """
        with pd.ExcelWriter(filepath, engine="openpyxl") as writer:
            # Sheet 1: Latest prices with indicators
            latest = self.get_latest_prices()
            pd.DataFrame(latest).to_excel(
                writer, sheet_name="Latest_Prices", index=False)

            # Sheet 2: Full daily prices
            pd.read_sql(
                "SELECT * FROM daily_prices ORDER BY ticker, date",
                self.engine
            ).to_excel(writer, sheet_name="Daily_Prices", index=False)

            # Sheet 3: Predictions
            preds = self.get_predictions_summary()
            pd.DataFrame(preds).to_excel(
                writer, sheet_name="Predictions", index=False)

            # Sheet 4: Sector performance
            sector = self.get_sector_performance()
            pd.DataFrame(sector).to_excel(
                writer, sheet_name="Sector_Performance", index=False)

            # Sheet 5: RSI signals
            rsi = self.get_rsi_signals()
            pd.DataFrame(rsi).to_excel(
                writer, sheet_name="RSI_Signals", index=False)

            # Sheet 6: MA signals
            ma = self.get_moving_average_signals()
            pd.DataFrame(ma).to_excel(
                writer, sheet_name="MA_Signals", index=False)

            # Sheet 7: Volatility ranking
            vol = self.get_volatility_ranking()
            pd.DataFrame(vol).to_excel(
                writer, sheet_name="Volatility", index=False)

        log.info(f"Excel exported to {filepath}")
