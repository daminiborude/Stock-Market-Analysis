# eda.py
# ─────────────────────────────────────────────────────────────
# PURPOSE: Exploratory Data Analysis for stock market data.
#
# Questions answered:
#   1. Price trends over time for all stocks
#   2. Daily return distributions (are they normal?)
#   3. Correlation between stocks
#   4. Volatility comparison
#   5. RSI distribution across stocks
#   6. Volume trends
#   7. Moving average analysis
#   8. Cumulative returns comparison
#   9. Drawdown analysis
#  10. Sector performance comparison
#
# All charts saved to exports/eda/
# ─────────────────────────────────────────────────────────────
import os
import logging
import numpy as np
import pandas as pd 
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from database import DatabaseManager
from config import EXPORT_DIR, STOCKS

log     = logging.getLogger(__name__)
EDA_DIR = os.path.join(EXPORT_DIR, "eda")
os.makedirs(EDA_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")
PALETTE = ["#1a73e8","#E24B4A","#1D9E75","#EF9F27",
           "#9C27B0","#00BCD4","#FF5722","#607D8B"]


class StockEDA:

    def __init__(self, db: DatabaseManager):
        self.db  = db
        self.df  = pd.read_sql(
            "SELECT * FROM daily_prices ORDER BY ticker, date",
            db.engine
        )
        self.df["date"] = pd.to_datetime(self.df["date"])
        self.tickers    = self.df["ticker"].unique().tolist()

    def run_all(self):
        print("\n" + "="*60)
        print("  📊 STOCK MARKET EDA")
        print("="*60)
        self.price_trends()
        self.return_distributions()
        self.correlation_matrix()
        self.volatility_comparison()
        self.rsi_analysis()
        self.volume_analysis()
        self.moving_average_crossover()
        self.cumulative_returns()
        self.bollinger_band_chart()
        self.sector_heatmap()
        print(f"\n✅ All EDA charts saved to: {EDA_DIR}\n")

    # ── 1. Price Trends ───────────────────────────────────────
    def price_trends(self):
        """
        Normalised price chart (base = 100).
        WHY normalise? Lets you compare $150 Apple vs $3000 Amazon
        on the same chart by setting all starting prices to 100.
        """
        fig, ax = plt.subplots(figsize=(14, 7))
        for i, ticker in enumerate(self.tickers):
            sub   = self.df[self.df["ticker"] == ticker].sort_values("date")
            norm  = sub["close_price"] / sub["close_price"].iloc[0] * 100
            ax.plot(sub["date"], norm, label=ticker,
                    color=PALETTE[i % len(PALETTE)], linewidth=1.8)

        ax.axhline(100, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
        ax.set_title("Normalised Price Performance (Base = 100)", fontsize=14)
        ax.set_xlabel("Date")
        ax.set_ylabel("Normalised Price")
        ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        plt.xticks(rotation=30)
        plt.tight_layout()
        self._save("01_price_trends.png")
        print("✓ Chart 1: Price trends")

    # ── 2. Return Distributions ───────────────────────────────
    def return_distributions(self):
        """
        Histogram of daily returns per stock.
        WHY: Shows if returns are normally distributed or fat-tailed.
        Fat tails = more extreme moves than normal distribution predicts.
        """
        n     = len(self.tickers)
        cols  = 4
        rows  = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(16, rows * 3.5))
        axes  = axes.flatten()

        for i, ticker in enumerate(self.tickers):
            sub = self.df[self.df["ticker"] == ticker]["daily_return"].dropna()
            axes[i].hist(sub, bins=50, color=PALETTE[i % len(PALETTE)],
                         alpha=0.75, edgecolor="white")
            axes[i].axvline(sub.mean(), color="red", linewidth=1.5, label=f"Mean: {sub.mean():.2f}%")
            axes[i].axvline(0, color="black", linewidth=0.8, linestyle="--")
            axes[i].set_title(f"{ticker}", fontsize=11)
            axes[i].set_xlabel("Daily Return (%)")
            axes[i].legend(fontsize=8)

        # Hide unused axes
        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)

        plt.suptitle("Daily Return Distributions", fontsize=14, y=1.01)
        plt.tight_layout()
        self._save("02_return_distributions.png")
        print("✓ Chart 2: Return distributions")

    # ── 3. Correlation Matrix ─────────────────────────────────
    def correlation_matrix(self):
        """
        Heatmap of return correlations between stocks.
        WHY: Helps with portfolio diversification.
        High correlation = stocks move together (less diversification).
        Low correlation = good diversification pair.
        """
        pivot = self.df.pivot_table(
            index="date", columns="ticker", values="daily_return"
        ).dropna()
        corr = pivot.corr()

        fig, ax = plt.subplots(figsize=(10, 8))
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(
            corr, mask=mask, annot=True, fmt=".2f",
            cmap="RdBu_r", center=0, ax=ax,
            linewidths=0.5, cbar_kws={"shrink": 0.8},
            vmin=-1, vmax=1
        )
        ax.set_title("Stock Return Correlation Matrix\n(1=perfect correlation, -1=inverse)", fontsize=13)
        plt.tight_layout()
        self._save("03_correlation_matrix.png")
        print("✓ Chart 3: Correlation matrix")

    # ── 4. Volatility Comparison ──────────────────────────────
    def volatility_comparison(self):
        """
        Bar chart: 30-day volatility (std dev of returns) per stock.
        WHY: Higher volatility = higher risk + higher potential reward.
        """
        vol_data = []
        for ticker in self.tickers:
            sub = self.df[self.df["ticker"] == ticker]["daily_return"].dropna()
            vol_data.append({
                "ticker"    : ticker,
                "volatility": sub.std(),
                "avg_return": sub.mean(),
            })
        vol_df = pd.DataFrame(vol_data).sort_values("volatility", ascending=False)

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Volatility bar
        bars = axes[0].bar(vol_df["ticker"], vol_df["volatility"],
                           color=PALETTE[:len(vol_df)], edgecolor="white")
        for bar in bars:
            axes[0].text(bar.get_x() + bar.get_width()/2,
                         bar.get_height() + 0.01,
                         f"{bar.get_height():.2f}%",
                         ha="center", fontsize=9)
        axes[0].set_title("30-Day Return Volatility (Std Dev)", fontsize=12)
        axes[0].set_ylabel("Volatility (%)")
        axes[0].tick_params(axis="x", rotation=30)

        # Risk-return scatter
        axes[1].scatter(vol_df["volatility"], vol_df["avg_return"],
                        color=PALETTE[:len(vol_df)], s=120, zorder=5)
        for _, row in vol_df.iterrows():
            axes[1].annotate(row["ticker"],
                             (row["volatility"], row["avg_return"]),
                             textcoords="offset points", xytext=(5, 5), fontsize=9)
        axes[1].axhline(0, color="gray", linestyle="--", linewidth=0.8)
        axes[1].set_title("Risk vs Return (Scatter)", fontsize=12)
        axes[1].set_xlabel("Volatility (Risk)")
        axes[1].set_ylabel("Avg Daily Return")

        plt.tight_layout()
        self._save("04_volatility_comparison.png")
        print("✓ Chart 4: Volatility comparison")

    # ── 5. RSI Analysis ───────────────────────────────────────
    def rsi_analysis(self):
        """
        RSI over time for all stocks.
        Zones: >70 = overbought (red), <30 = oversold (green).
        """
        n     = len(self.tickers)
        cols  = 2
        rows  = (n + 1) // 2
        fig, axes = plt.subplots(rows, cols, figsize=(15, rows * 3))
        axes  = axes.flatten()

        for i, ticker in enumerate(self.tickers):
            sub = self.df[self.df["ticker"] == ticker].sort_values("date")
            ax  = axes[i]
            ax.plot(sub["date"], sub["rsi"], color=PALETTE[i % len(PALETTE)],
                    linewidth=1.5, label=ticker)
            ax.axhline(70, color="#E24B4A", linestyle="--", linewidth=1, alpha=0.7)
            ax.axhline(30, color="#1D9E75", linestyle="--", linewidth=1, alpha=0.7)
            ax.fill_between(sub["date"], 70, 100, alpha=0.08, color="#E24B4A")
            ax.fill_between(sub["date"], 0, 30,  alpha=0.08, color="#1D9E75")
            ax.set_ylim(0, 100)
            ax.set_title(f"{ticker} — RSI ({sub['rsi'].iloc[-1]:.1f})", fontsize=11)
            ax.set_ylabel("RSI")
            ax.text(0.02, 0.92, "Overbought", transform=ax.transAxes,
                    color="#E24B4A", fontsize=8)
            ax.text(0.02, 0.04, "Oversold", transform=ax.transAxes,
                    color="#1D9E75", fontsize=8)

        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)

        plt.suptitle("RSI (Relative Strength Index) Analysis", fontsize=14, y=1.01)
        plt.tight_layout()
        self._save("05_rsi_analysis.png")
        print("✓ Chart 5: RSI analysis")

    # ── 6. Volume Analysis ────────────────────────────────────
    def volume_analysis(self):
        """Volume bar chart with price overlay for top 4 stocks."""
        top4 = self.tickers[:4]
        fig, axes = plt.subplots(4, 1, figsize=(14, 14))

        for i, ticker in enumerate(top4):
            sub = self.df[self.df["ticker"] == ticker].sort_values("date").tail(180)
            ax1 = axes[i]
            ax2 = ax1.twinx()

            ax1.bar(sub["date"], sub["volume"] / 1e6, alpha=0.4,
                    color=PALETTE[i], label="Volume (M)")
            ax2.plot(sub["date"], sub["close_price"], color=PALETTE[i],
                     linewidth=1.8, label="Price")
            ax1.set_ylabel("Volume (Millions)", color=PALETTE[i])
            ax2.set_ylabel("Price ($)", color="black")
            ax1.set_title(f"{ticker} — Price & Volume (Last 180 Days)", fontsize=11)

        plt.suptitle("Volume Analysis", fontsize=14, y=1.01)
        plt.tight_layout()
        self._save("06_volume_analysis.png")
        print("✓ Chart 6: Volume analysis")

    # ── 7. Moving Average Crossover ───────────────────────────
    def moving_average_crossover(self):
        """
        MA20 vs MA50 crossover chart — Golden Cross / Death Cross.
        Green shading = MA20 > MA50 (bullish period).
        Red shading   = MA20 < MA50 (bearish period).
        """
        top4 = self.tickers[:4]
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        axes = axes.flatten()

        for i, ticker in enumerate(top4):
            sub = self.df[self.df["ticker"] == ticker].sort_values("date").tail(365)
            ax  = axes[i]
            ax.plot(sub["date"], sub["close_price"], color="black",
                    linewidth=1.2, alpha=0.7, label="Price")
            ax.plot(sub["date"], sub["ma_20"], color="#1a73e8",
                    linewidth=1.5, label="MA20")
            ax.plot(sub["date"], sub["ma_50"], color="#E24B4A",
                    linewidth=1.5, label="MA50")

            # Shade bullish / bearish regions
            ax.fill_between(sub["date"],
                            sub["close_price"].min(),
                            sub["close_price"].max(),
                            where=sub["ma_20"] > sub["ma_50"],
                            alpha=0.06, color="#1D9E75", label="Bullish zone")
            ax.fill_between(sub["date"],
                            sub["close_price"].min(),
                            sub["close_price"].max(),
                            where=sub["ma_20"] < sub["ma_50"],
                            alpha=0.06, color="#E24B4A", label="Bearish zone")

            ax.set_title(f"{ticker} — MA20 vs MA50 (Last 365 Days)", fontsize=11)
            ax.legend(fontsize=8)
            ax.set_ylabel("Price ($)")

        plt.suptitle("Moving Average Crossover Analysis", fontsize=14)
        plt.tight_layout()
        self._save("07_ma_crossover.png")
        print("✓ Chart 7: MA crossover")

    # ── 8. Cumulative Returns ─────────────────────────────────
    def cumulative_returns(self):
        """
        Area chart: total % gain/loss since data start.
        Best single chart for comparing stock performance.
        """
        fig, ax = plt.subplots(figsize=(14, 7))

        for i, ticker in enumerate(self.tickers):
            sub   = self.df[self.df["ticker"] == ticker].sort_values("date")
            final = sub["cum_return"].iloc[-1]
            ax.plot(sub["date"], sub["cum_return"],
                    color=PALETTE[i % len(PALETTE)],
                    linewidth=2, label=f"{ticker} ({final:+.1f}%)")

        ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
        ax.fill_between(
            self.df["date"].sort_values().unique(),
            0, 0, alpha=0
        )
        ax.set_title("Cumulative Return Since Start (%)", fontsize=14)
        ax.set_xlabel("Date")
        ax.set_ylabel("Cumulative Return (%)")
        ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left")
        plt.xticks(rotation=30)
        plt.tight_layout()
        self._save("08_cumulative_returns.png")
        print("✓ Chart 8: Cumulative returns")

    # ── 9. Bollinger Bands ────────────────────────────────────
    def bollinger_band_chart(self):
        """
        Bollinger Band chart for AAPL + TSLA.
        Price touching upper band → potentially overbought.
        Price touching lower band → potentially oversold.
        """
        tickers = [self.tickers[0], self.tickers[4]] if len(self.tickers) > 4 else self.tickers[:2]
        fig, axes = plt.subplots(len(tickers), 1, figsize=(14, 6 * len(tickers)))
        if len(tickers) == 1:
            axes = [axes]

        for i, ticker in enumerate(tickers):
            sub = self.df[self.df["ticker"] == ticker].sort_values("date").tail(120)
            ax  = axes[i]

            ax.plot(sub["date"], sub["close_price"],
                    color="black", linewidth=1.5, label="Close")
            ax.plot(sub["date"], sub["bb_upper"],
                    color="#E24B4A", linewidth=1, linestyle="--", label="Upper Band")
            ax.plot(sub["date"], sub["bb_middle"],
                    color="#1a73e8", linewidth=1, linestyle="--", label="Middle Band (MA20)")
            ax.plot(sub["date"], sub["bb_lower"],
                    color="#1D9E75", linewidth=1, linestyle="--", label="Lower Band")
            ax.fill_between(sub["date"], sub["bb_upper"], sub["bb_lower"],
                            alpha=0.08, color="#1a73e8")
            ax.set_title(f"{ticker} — Bollinger Bands (Last 120 Days)", fontsize=12)
            ax.set_ylabel("Price ($)")
            ax.legend(fontsize=9)

        plt.tight_layout()
        self._save("09_bollinger_bands.png")
        print("✓ Chart 9: Bollinger bands")

    # ── 10. Sector Heatmap ────────────────────────────────────
    def sector_heatmap(self):
        """
        Heatmap of returns by stock by month.
        WHY: Shows seasonality patterns — do tech stocks dip in summer?
        """
        df = self.df.copy()
        df["month"] = df["date"].dt.to_period("M").astype(str)
        monthly = (
            df.groupby(["ticker", "month"])["daily_return"]
            .mean()
            .reset_index()
        )
        pivot = monthly.pivot(index="ticker", columns="month", values="daily_return")

        # Keep last 12 months
        pivot = pivot.iloc[:, -12:]

        fig, ax = plt.subplots(figsize=(16, 6))
        sns.heatmap(
            pivot, annot=True, fmt=".2f",
            cmap="RdYlGn", center=0, ax=ax,
            linewidths=0.5, cbar_kws={"label": "Avg Daily Return (%)"},
        )
        ax.set_title("Monthly Average Daily Return Heatmap (%)\n(Green = positive, Red = negative)",
                     fontsize=13)
        ax.set_xlabel("Month")
        ax.set_ylabel("Stock")
        plt.tight_layout()
        self._save("10_monthly_return_heatmap.png")
        print("✓ Chart 10: Monthly return heatmap")

    def _save(self, filename: str):
        path = os.path.join(EDA_DIR, filename)
        plt.savefig(path, dpi=120, bbox_inches="tight")
        plt.close()
