# dashboard.py
# ─────────────────────────────────────────────────────────────
# PURPOSE: Flask web dashboard for the stock analyser.
# 
# Features:
#   - Live watchlist with price + signal cards
#   - EDA charts gallery
#   - AI prediction table with BUY/SELL/HOLD signals
#   - Sector performance
#   - REST API for Power BI / external use
# ─────────────────────────────────────────────────────────────
import os
import logging
from flask import Flask, jsonify, render_template_string, send_file, request
from flask_cors import CORS
from database import DatabaseManager
from config import FLASK_HOST, FLASK_PORT, FLASK_DEBUG, EXPORT_DIR

log = logging.getLogger(__name__)
app = Flask(__name__)
CORS(app)
db  = DatabaseManager()

DASHBOARD_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>📈 Stock Market Analyser</title>
<style>
  :root{ --blue:#1a73e8; --red:#E24B4A; --green:#1D9E75; --amber:#EF9F27; --bg:#f5f7fa; }
  *{ box-sizing:border-box; margin:0; padding:0; font-family:'Segoe UI',sans-serif; }
  body{ background:var(--bg); color:#333; }
  nav { background:var(--blue); color:white; padding:14px 28px;
        display:flex; align-items:center; justify-content:space-between; }
  nav h1{ font-size:1.2rem; }
  .btn{ padding:8px 18px; background:rgba(255,255,255,0.2); color:white;
        border:none; border-radius:6px; cursor:pointer; font-size:0.85rem; }
  .container{ max-width:1300px; margin:0 auto; padding:24px 16px; }
  /* Watchlist cards */
  .watchlist{ display:grid; grid-template-columns:repeat(auto-fill,minmax(190px,1fr));
              gap:14px; margin-bottom:28px; }
  .stock-card{ background:white; border-radius:10px; padding:16px;
               box-shadow:0 2px 8px rgba(0,0,0,0.07); border-top:3px solid var(--blue); }
  .stock-card.up  { border-top-color:var(--green); }
  .stock-card.down{ border-top-color:var(--red); }
  .stock-card .ticker{ font-size:1.1rem; font-weight:700; }
  .stock-card .price { font-size:1.5rem; font-weight:700; margin:4px 0; }
  .stock-card .change{ font-size:0.9rem; font-weight:600; }
  .stock-card .signal{ display:inline-block; padding:2px 10px; border-radius:12px;
                       font-size:0.75rem; font-weight:700; margin-top:6px; }
  .sig-BUY { background:#e8f5e9; color:#1b5e20; }
  .sig-SELL{ background:#fce8e6; color:#c62828; }
  .sig-HOLD{ background:#fff3e0; color:#e65100; }
  /* Tables */
  .card{ background:white; border-radius:10px; padding:20px;
         box-shadow:0 2px 8px rgba(0,0,0,0.07); margin-bottom:24px; }
  .card h3{ font-size:1rem; margin-bottom:14px; color:#444; }
  table{ width:100%; border-collapse:collapse; font-size:0.85rem; }
  th { background:#f1f3f4; padding:10px 12px; text-align:left; font-weight:600; color:#555; }
  td { padding:9px 12px; border-bottom:1px solid #f5f5f5; }
  tr:hover td{ background:#fafafa; }
  .green{ color:var(--green); font-weight:600; }
  .red  { color:var(--red);   font-weight:600; }
  /* Charts grid */
  .chart-grid{ display:grid; grid-template-columns:repeat(auto-fill,minmax(320px,1fr));
               gap:16px; margin-bottom:24px; }
  .chart-card{ background:white; border-radius:10px; overflow:hidden;
               box-shadow:0 2px 8px rgba(0,0,0,0.07); }
  .chart-card img{ width:100%; display:block; }
  .chart-card p  { padding:10px 14px; font-size:0.8rem; color:#666; }
  .grid2{ display:grid; grid-template-columns:1fr 1fr; gap:20px; }
  @media(max-width:700px){ .grid2{ grid-template-columns:1fr; } }
  .rsi-OVERBOUGHT{ color:#c62828; font-weight:600; }
  .rsi-OVERSOLD  { color:#1b5e20; font-weight:600; }
  .rsi-NEUTRAL   { color:#888; }
  .ma-BULLISH    { color:var(--green); font-weight:600; }
  .ma-BEARISH    { color:var(--red);   font-weight:600; }
</style>
</head>
<body>
<nav>
  <h1>📈 Stock Market Analyser</h1>
  <div style="display:flex;gap:8px">
    <a href="/export/excel"><button class="btn">📥 Download Excel (Power BI)</button></a>
    <a href="/api/predictions"><button class="btn">🤖 AI Signals API</button></a>
  </div>
</nav>

<div class="container">

  <!-- Watchlist -->
  <h3 style="margin-bottom:12px;color:#444">📊 Live Watchlist</h3>
  <div class="watchlist" id="watchlist"></div>

  <!-- AI Predictions + Sector -->
  <div class="grid2">
    <div class="card">
      <h3>🤖 AI Price Predictions (LSTM)</h3>
      <table id="predTable">
        <thead>
          <tr><th>Stock</th><th>Current</th><th>Predicted</th><th>Change</th><th>Signal</th><th>Confidence</th></tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
    <div class="card">
      <h3>🏢 Sector Performance</h3>
      <table id="sectorTable">
        <thead><tr><th>Sector</th><th>Stocks</th><th>Avg Return</th><th>Avg RSI</th></tr></thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

  <!-- RSI + MA Signals -->
  <div class="grid2">
    <div class="card">
      <h3>📡 RSI Signals</h3>
      <table id="rsiTable">
        <thead><tr><th>Stock</th><th>RSI</th><th>Signal</th><th>Price</th><th>Return%</th></tr></thead>
        <tbody></tbody>
      </table>
    </div>
    <div class="card">
      <h3>📈 Moving Average Signals</h3>
      <table id="maTable">
        <thead><tr><th>Stock</th><th>MA20</th><th>MA50</th><th>Signal</th><th>Spread%</th></tr></thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

  <!-- EDA Charts -->
  <h3 style="margin-bottom:14px;color:#444">📈 EDA Charts</h3>
  <div class="chart-grid" id="chartGrid"></div>

</div>

<script>
  const CHART_FILES = [
    ["01_price_trends.png",          "Normalised Price Trends"],
    ["02_return_distributions.png",  "Daily Return Distributions"],
    ["03_correlation_matrix.png",    "Stock Correlation Matrix"],
    ["04_volatility_comparison.png", "Volatility vs Return"],
    ["05_rsi_analysis.png",          "RSI Analysis"],
    ["06_volume_analysis.png",       "Volume Analysis"],
    ["07_ma_crossover.png",          "Moving Average Crossover"],
    ["08_cumulative_returns.png",    "Cumulative Returns"],
    ["09_bollinger_bands.png",       "Bollinger Bands"],
    ["10_monthly_return_heatmap.png","Monthly Return Heatmap"],
  ];

  async function loadWatchlist() {
    const stocks = await fetch("/api/latest").then(r => r.json());
    const grid   = document.getElementById("watchlist");
    stocks.forEach(s => {
      const up  = s.daily_return >= 0;
      const div = document.createElement("div");
      div.className = `stock-card ${up ? "up" : "down"}`;
      div.innerHTML = `
        <div class="ticker">${s.ticker}</div>
        <div style="font-size:0.75rem;color:#888">${s.name||""}</div>
        <div class="price">$${s.close_price?.toFixed(2)}</div>
        <div class="change ${up?"green":"red"}">${up?"+":""}${s.daily_return?.toFixed(2)}%</div>
        <div style="font-size:0.78rem;color:#888;margin-top:4px">RSI: ${s.rsi?.toFixed(1)}</div>`;
      grid.appendChild(div);
    });
  }

  async function loadPredictions() {
    const rows  = await fetch("/api/predictions").then(r => r.json());
    const tbody = document.querySelector("#predTable tbody");
    rows.forEach(r => {
      const up  = r.price_change_pct >= 0;
      const tr  = document.createElement("tr");
      tr.innerHTML = `
        <td><strong>${r.ticker}</strong></td>
        <td>$${r.current_price?.toFixed(2)}</td>
        <td>$${r.predicted_price?.toFixed(2)}</td>
        <td class="${up?"green":"red"}">${up?"+":""}${r.price_change_pct?.toFixed(2)}%</td>
        <td><span class="signal sig-${r.signal}">${r.signal}</span></td>
        <td>${(r.confidence*100)?.toFixed(0)}%</td>`;
      tbody.appendChild(tr);
    });
  }

  async function loadSector() {
    const rows  = await fetch("/api/sectors").then(r => r.json());
    const tbody = document.querySelector("#sectorTable tbody");
    rows.forEach(r => {
      const up = r.avg_daily_return >= 0;
      const tr = document.createElement("tr");
      tr.innerHTML = `<td>${r.sector}</td><td>${r.stock_count}</td>
        <td class="${up?"green":"red"}">${up?"+":""}${(r.avg_daily_return*100).toFixed(3)}%</td>
        <td>${r.avg_rsi?.toFixed(1)}</td>`;
      tbody.appendChild(tr);
    });
  }

  async function loadRSI() {
    const rows  = await fetch("/api/rsi").then(r => r.json());
    const tbody = document.querySelector("#rsiTable tbody");
    rows.forEach(r => {
      const tr = document.createElement("tr");
      const up = r.daily_return >= 0;
      tr.innerHTML = `<td><strong>${r.ticker}</strong></td>
        <td><strong>${r.rsi?.toFixed(1)}</strong></td>
        <td class="rsi-${r.rsi_signal}">${r.rsi_signal}</td>
        <td>$${r.close_price?.toFixed(2)}</td>
        <td class="${up?"green":"red"}">${up?"+":""}${r.daily_return?.toFixed(2)}%</td>`;
      tbody.appendChild(tr);
    });
  }

  async function loadMA() {
    const rows  = await fetch("/api/ma-signals").then(r => r.json());
    const tbody = document.querySelector("#maTable tbody");
    rows.forEach(r => {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td><strong>${r.ticker}</strong></td>
        <td>$${r.ma_20?.toFixed(2)}</td>
        <td>$${r.ma_50?.toFixed(2)}</td>
        <td class="ma-${r.ma_signal}">${r.ma_signal}</td>
        <td>${r.ma_spread_pct?.toFixed(2)}%</td>`;
      tbody.appendChild(tr);
    });
  }

  function loadCharts() {
    const grid = document.getElementById("chartGrid");
    CHART_FILES.forEach(([file, label]) => {
      const card = document.createElement("div");
      card.className = "chart-card";
      card.innerHTML = `<img src="/charts/eda/${file}"
          onerror="this.parentElement.style.display='none'">
        <p>${label}</p>`;
      grid.appendChild(card);
    });
  }

  loadWatchlist();
  loadPredictions();
  loadSector();
  loadRSI();
  loadMA();
  loadCharts();
</script>
</body>
</html>
"""

@app.route("/")
def index():
    return render_template_string(DASHBOARD_HTML)

@app.route("/api/latest")
def latest():
    return jsonify(db.get_latest_prices())

@app.route("/api/predictions")
def predictions():
    return jsonify(db.get_predictions_summary())

@app.route("/api/sectors")
def sectors():
    return jsonify(db.get_sector_performance())

@app.route("/api/rsi")
def rsi():
    return jsonify(db.get_rsi_signals())

@app.route("/api/ma-signals")
def ma_signals():
    return jsonify(db.get_moving_average_signals())

@app.route("/api/history/<ticker>")
def history(ticker):
    days = int(request.args.get("days", 180))
    return jsonify(db.get_price_history(ticker.upper(), days))

@app.route("/charts/<folder>/<filename>")
def charts(folder, filename):
    path = os.path.join(EXPORT_DIR, folder, filename)
    if os.path.exists(path):
        return send_file(path, mimetype="image/png")
    return "", 404

@app.route("/export/excel")
def export_excel():
    path = os.path.join(EXPORT_DIR, "stock_analyser_powerbi.xlsx")
    db.export_to_excel(path)
    return send_file(path, as_attachment=True,
                     download_name="stock_analyser_powerbi.xlsx")


def run_dashboard():
    log.info(f"Dashboard at http://localhost:{FLASK_PORT}")
    app.run(host=FLASK_HOST, port=FLASK_PORT, debug=FLASK_DEBUG)
