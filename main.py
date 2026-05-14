# main.py
# ─────────────────────────────────────────────────────────────
# CLI entry point — 6 commands:
#
#   fetch      → download stock data + compute indicators → SQLite
#   eda        → run all 10 EDA charts
#   train      → train LSTM model for each stock
#   predict    → generate predictions + signals + export Excel
#   dashboard  → launch Flask web dashboard
#   all        → run all steps end to end
# ─────────────────────────────────────────────────────────────
import logging
import argparse
import sys
import os
from rich.console import Console
from rich.panel   import Panel
from rich.table   import Table

sys.stdout.reconfigure(encoding='utf-8')

logging.basicConfig( 
    level   = logging.INFO,
    format  = "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers= [
        logging.FileHandler("stock_analyser.log"),
        logging.StreamHandler(sys.stdout),
    ]
)
log     = logging.getLogger(__name__)
console = Console()


def print_header():
    console.print(Panel.fit(
        "[bold blue]📈 AI-Powered Stock Market Analyser[/bold blue]\n"
        "[dim]Python · LSTM · Technical Indicators · SQL · Flask · Power BI[/dim]",
        border_style="blue"
    ))


def cmd_fetch(args):
    """Download stock data and compute all technical indicators."""
    print_header()
    console.print("\n[yellow]📥 Step 1: Fetching stock data...[/yellow]")

    from database import DatabaseManager
    from data_fetcher import fetch_all_stocks
    from config import STOCKS

    db = DatabaseManager()
    db.init_tables()
    db.save_stocks([
        {"ticker": s["ticker"], "name": s["name"], "sector": s["sector"]}
        for s in STOCKS
    ])

    with console.status("[bold green]Downloading from Yahoo Finance..."):
        all_data = fetch_all_stocks(db)

    console.print(f"\n[green]✅ {len(all_data)} stocks fetched and saved to SQLite[/green]")

    # Show summary table
    table = Table(title="Fetched Stocks", border_style="blue")
    table.add_column("Ticker", style="cyan")
    table.add_column("Rows",   style="white")
    table.add_column("Date Range")
    for ticker, df in all_data.items():
        if not df.empty:
            dates = f"{df['date'].min()} → {df['date'].max()}"
            table.add_row(ticker, str(len(df)), dates)
    console.print(table)

    # Show latest prices
    latest = db.get_latest_prices()
    price_table = Table(title="Latest Prices", border_style="dim")
    price_table.add_column("Ticker")
    price_table.add_column("Price", style="bold")
    price_table.add_column("Daily Return")
    price_table.add_column("RSI")
    price_table.add_column("MA Signal")
    for row in latest:
        ret_color = "green" if row["daily_return"] > 0 else "red"
        ma_signal = "🟢 Bullish" if row["ma_20"] and row["ma_50"] and row["ma_20"] > row["ma_50"] else "🔴 Bearish"
        price_table.add_row(
            row["ticker"],
            f"${row['close_price']:.2f}",
            f"[{ret_color}]{row['daily_return']:+.2f}%[/{ret_color}]",
            f"{row['rsi']:.1f}" if row["rsi"] else "N/A",
            ma_signal,
        )
    console.print(price_table)


def cmd_eda(args):
    """Run all 10 EDA charts."""
    print_header()
    console.print("\n[yellow]📊 Step 2: Running EDA...[/yellow]")
    from database import DatabaseManager
    from eda import StockEDA
    db  = DatabaseManager()
    eda = StockEDA(db)
    eda.run_all()
    console.print("[green]✅ EDA complete — 10 charts saved to exports/eda/[/green]")


def cmd_train(args):
    """Train LSTM model for each stock."""
    print_header()
    console.print("\n[yellow]🤖 Step 3: Training LSTM models...[/yellow]")
    import pandas as pd
    from database import DatabaseManager
    from model import LSTMStockPredictor
    from config import STOCKS

    db = DatabaseManager()

    print("\n" + "="*60)
    print("  LSTM TRAINING RESULTS")
    print("="*60)

    for stock in STOCKS:
        ticker = stock["ticker"]
        try:
            df = pd.read_sql(
                f"SELECT * FROM daily_prices WHERE ticker='{ticker}' ORDER BY date",
                db.engine
            )
            if len(df) < 100:
                console.print(f"[red]  {ticker}: not enough data[/red]")
                continue

            predictor = LSTMStockPredictor(ticker)
            metrics   = predictor.train(df)
            console.print(
                f"  [green]✓ {ticker}[/green] — "
                f"RMSE: ${metrics['rmse']:.2f}  "
                f"MAE: ${metrics['mae']:.2f}  "
                f"MAPE: {metrics['mape']:.1f}%"
            )
        except Exception as e:
            console.print(f"  [red]✗ {ticker} failed: {e}[/red]")

    console.print("[green]\n✅ All models trained and saved to models/[/green]")


def cmd_predict(args):
    """Generate predictions for all stocks and export Excel."""
    print_header()
    console.print("\n[yellow]🔮 Step 4: Generating predictions...[/yellow]")
    import pandas as pd
    from database import DatabaseManager
    from model import LSTMStockPredictor
    from config import STOCKS, EXPORT_DIR

    db = DatabaseManager()

    signal_table = Table(title="AI Predictions + Signals", border_style="blue")
    signal_table.add_column("Ticker", style="cyan bold")
    signal_table.add_column("Current Price")
    signal_table.add_column("Predicted (Next Day)")
    signal_table.add_column("Change %")
    signal_table.add_column("Signal")
    signal_table.add_column("Confidence")

    for stock in STOCKS:
        ticker = stock["ticker"]
        try:
            df = pd.read_sql(
                f"SELECT * FROM daily_prices WHERE ticker='{ticker}' ORDER BY date",
                db.engine
            )
            if df.empty:
                continue

            predictor = LSTMStockPredictor(ticker)
            result    = predictor.predict_next(df)

            # Add metrics
            result["model_rmse"] = 0.0
            result["model_mae"]  = 0.0
            db.save_prediction(result)

            chg   = result["price_change_pct"]
            color = "green" if chg > 0 else "red"
            sig_color = {"BUY": "green", "SELL": "red", "HOLD": "yellow"}.get(
                result["signal"], "white")

            signal_table.add_row(
                ticker,
                f"${result['current_price']:.2f}",
                f"${result['predicted_price']:.2f}",
                f"[{color}]{chg:+.2f}%[/{color}]",
                f"[{sig_color}]{result['signal']}[/{sig_color}]",
                f"{result['confidence']*100:.0f}%",
            )

        except Exception as e:
            console.print(f"[red]  {ticker}: {e}[/red]")

    console.print(signal_table)

    # Export Excel for Power BI
    excel_path = os.path.join(EXPORT_DIR, "stock_analyser_powerbi.xlsx")
    db.export_to_excel(excel_path)
    console.print(f"\n[cyan]📥 Excel exported → {excel_path}[/cyan]")
    console.print("[dim]   Connect this to Power BI to build your dashboard[/dim]")


def cmd_dashboard(args):
    """Launch Flask web dashboard."""
    print_header()
    console.print("\n[yellow]🌐 Step 5: Launching dashboard...[/yellow]")
    console.print("[cyan]   Open http://localhost:5000 in your browser[/cyan]")
    from dashboard import run_dashboard
    run_dashboard()


def cmd_all(args):
    """Run all steps end to end."""
    cmd_fetch(args)
    cmd_eda(args)
    cmd_train(args)
    cmd_predict(args)
    cmd_dashboard(args)


def build_cli():
    parser = argparse.ArgumentParser(
        prog        = "stock_analyser",
        description = "📈 AI-Powered Stock Market Analyser",
        epilog      = (
            "Steps (run in order):\n"
            "  python main.py fetch      # 1. Download OHLCV + indicators → SQLite\n"
            "  python main.py eda        # 2. Generate 10 EDA charts\n"
            "  python main.py train      # 3. Train LSTM per stock\n"
            "  python main.py predict    # 4. Predict + signals + export Excel\n"
            "  python main.py dashboard  # 5. Web dashboard\n"
            "  python main.py all        # Run everything at once\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command")
    sub.required = True

    sub.add_parser("fetch",     help="Download stock data + compute indicators").set_defaults(func=cmd_fetch)
    sub.add_parser("eda",       help="Run EDA + generate 10 charts").set_defaults(func=cmd_eda)
    sub.add_parser("train",     help="Train LSTM model per stock").set_defaults(func=cmd_train)
    sub.add_parser("predict",   help="Generate predictions + export Excel").set_defaults(func=cmd_predict)
    sub.add_parser("dashboard", help="Launch Flask web dashboard").set_defaults(func=cmd_dashboard)
    sub.add_parser("all",       help="Run all steps end to end").set_defaults(func=cmd_all)

    return parser


if __name__ == "__main__":
    cli  = build_cli()
    args = cli.parse_args()
    args.func(args)
