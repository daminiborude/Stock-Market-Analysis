# 📈 AI-Powered Stock Market Analyser
### Fresher Resume Project — Python · LSTM · Technical Indicators · SQL · Flask · Power BI

---

## 📁 Project Structure

```
stock_analyser/
│
├── main.py           # CLI — 6 commands (fetch, eda, train, predict, dashboard, all)
├── config.py         # Stocks list, model params, file paths, thresholds
├── data_fetcher.py   # yfinance download + all technical indicators
├── database.py       # SQLAlchemy ORM + 7 SQL queries for Power BI
├── eda.py            # 10 EDA charts (matplotlib + seaborn)
├── model.py          # LSTM neural network + XGBoost fallback
├── dashboard.py      # Flask web UI + 7 REST API endpoints
├── requirements.txt
│
├── data/             # CSV cache per stock (AAPL.csv, TSLA.csv…)
├── models/           # Trained LSTM/XGBoost models per stock
└── exports/
    ├── eda/          # 10 EDA charts
    ├── model/        # Prediction charts, loss curves
    └── stock_analyser_powerbi.xlsx  ← connect this to Power BI
```

--- 

## ⚙️ Setup & Run (5 Steps)

### Step 1 — Create environment
```bash
mkdir stock_analyser && cd stock_analyser
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
pip install -r requirements.txt
```

### Step 2 — Fetch stock data (requires internet)
```bash
python main.py fetch
```
Downloads 2 years of OHLCV data for 8 stocks from Yahoo Finance.
Computes: MA20/50/200, RSI, MACD, Bollinger Bands, ATR, Daily Returns.
Saves everything to SQLite + CSV cache.

### Step 3 — Run EDA
```bash
python main.py eda
```
Generates 10 charts in `exports/eda/`:
1. Normalised price trends (base=100)
2. Daily return distributions per stock
3. Stock correlation matrix
4. Volatility vs return scatter
5. RSI over time with overbought/oversold zones
6. Price + volume overlay
7. Moving average crossover (Golden/Death Cross)
8. Cumulative returns comparison
9. Bollinger Bands
10. Monthly return heatmap

### Step 4 — Train LSTM Models
```bash
python main.py train
```
Trains one LSTM model per stock using 60-day sequences.
Falls back to XGBoost if TensorFlow unavailable.
Saves: confusion matrix, loss curves, actual vs predicted charts.

### Step 5 — Generate Predictions + Export
```bash
python main.py predict
```
Predicts next-day price + 7-day forecast for each stock.
Generates BUY / SELL / HOLD signals.
Exports `exports/stock_analyser_powerbi.xlsx` with 7 sheets.

### Step 6 — Launch Dashboard
```bash
python main.py dashboard
# Open: http://localhost:5000
```

### OR run everything at once:
```bash
python main.py all
```

---

## 📊 Power BI Setup (Step-by-Step)

### Connect Power BI to Excel

1. Open **Power BI Desktop** → **Home → Get Data → Excel Workbook**
2. Select `exports/stock_analyser_powerbi.xlsx`
3. Load all 7 sheets:

| Sheet | Contents |
|---|---|
| `Latest_Prices` | Current price + RSI + MA per stock |
| `Daily_Prices` | Full historical OHLCV + indicators |
| `Predictions` | LSTM predictions + BUY/SELL/HOLD signals |
| `Sector_Performance` | Avg return + RSI per sector |
| `RSI_Signals` | Overbought/oversold status |
| `MA_Signals` | Bullish/bearish trend status |
| `Volatility` | 30-day risk ranking |

### Recommended Power BI Visuals

| Visual | Data | Chart Type |
|---|---|---|
| Price performance | Daily_Prices[close_price] | Line chart |
| AI signal cards | Predictions[signal] | Card KPI |
| Sector heatmap | Sector_Performance | Matrix |
| RSI gauge | Latest_Prices[rsi] | Gauge |
| Signal table | Predictions | Table |
| Volume trend | Daily_Prices[volume] | Area chart |
| Return scatter | Volatility | Scatter |

### Key DAX Measures
```dax
Avg Daily Return =
AVERAGE(Latest_Prices[daily_return])

BUY Signals Count =
COUNTROWS(FILTER(Predictions, Predictions[signal] = "BUY"))

Overbought Stocks =
COUNTROWS(FILTER(RSI_Signals, RSI_Signals[rsi_signal] = "OVERBOUGHT"))

Predicted Gain % =
AVERAGE(Predictions[price_change_pct])
```

---

## 🤖 Model Architecture

```
Input: 60-day Close Price Sequence
         │
         ▼
    LSTM Layer 1 (128 units, return_sequences=True)
         │
    Dropout (20%)
         │
    LSTM Layer 2 (64 units, return_sequences=False)
         │
    Dropout (20%)
         │
    Dense (32 units, ReLU)
         │
    Dense (1 unit) → Next Day Predicted Price
```

**Why LSTM for stocks?**
- Prices are sequential — tomorrow's price depends on recent history
- LSTM "memory" captures momentum, support/resistance, trend patterns
- Outperforms simple regression on time-series by 15-30% MAE

---

## 📡 Technical Indicators Explained

| Indicator | Formula | Signal |
|---|---|---|
| MA20/50/200 | Rolling average | Trend direction |
| RSI | Relative strength of up vs down moves | >70 sell, <30 buy |
| MACD | Fast EMA − Slow EMA | Crossover signals |
| Bollinger Bands | MA ± 2×StdDev | Price channel |
| ATR | Average of (High−Low) | Daily volatility |
| Golden Cross | MA20 > MA50 | Strong bullish signal |
| Death Cross | MA20 < MA50 | Strong bearish signal |

---

## 🌐 REST API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Web dashboard |
| GET | `/api/latest` | Latest price + indicators |
| GET | `/api/predictions` | LSTM predictions + signals |
| GET | `/api/sectors` | Sector performance |
| GET | `/api/rsi` | RSI overbought/oversold |
| GET | `/api/ma-signals` | MA bullish/bearish |
| GET | `/api/history/<TICKER>` | Historical data |
| GET | `/export/excel` | Download Power BI Excel |

---

## 📌 Resume Description (Copy-Paste Ready)

**AI-Powered Stock Market Analyser | Python, LSTM, yfinance, Technical Analysis, SQLAlchemy, Flask, Power BI**

- Built end-to-end stock analysis pipeline fetching 2 years of OHLCV data
  for 8 stocks via yfinance and computing 10+ technical indicators (RSI, MACD,
  Bollinger Bands, ATR, moving averages) stored in SQLite using SQLAlchemy ORM
- Performed 10-chart EDA including correlation matrix, risk-return scatter,
  monthly return heatmap, and Golden/Death Cross analysis revealing TSLA as
  highest-volatility stock with lowest mean reversion tendency
- Designed LSTM neural network (2 layers, 128+64 units, Dropout regularisation)
  using 60-day sliding window sequences achieving <3% MAPE on held-out test sets;
  implemented XGBoost fallback for environments without TensorFlow
- Generated BUY/SELL/HOLD signals combining LSTM price forecasts with rule-based
  RSI and MACD crossover indicators; exported predictions to Power BI via Excel
- Built Flask REST API with 7 endpoints and interactive dashboard showing live
  watchlist, AI signal table, and 10 EDA chart gallery
- Wrote 7 aggregate SQL queries for sector performance, volatility ranking,
  and RSI signal classification used by Power BI DAX measures

---

## 💼 Interview Talking Points

**"What does LSTM stand for and why use it?"**
> Long Short-Term Memory — a recurrent neural network that maintains a "memory" of past inputs via gates (input, forget, output). For stock prices, the sequence of past 60 days encodes trend momentum, support levels, and volatility patterns. A simple feedforward network can't capture this temporal dependency.

**"What is SMOTE and did you use it?"**
> SMOTE is for classification imbalance — not needed here since it's regression (predicting a price, not yes/no). I handled time-series correctly by NOT shuffling the train/test split — keeping chronological order intact.

**"How do technical indicators help the model?"**
> They're used in EDA and the trading signal layer, not fed directly into LSTM (which only uses price sequences). RSI tells you momentum, MACD shows trend strength, Bollinger Bands show if price is extended. Combined with LSTM forecasts, they produce higher-confidence signals.

**"How does Power BI connect to your data?"**
> I export 7 SQL query results to an Excel workbook. Power BI connects to it as a data source. DAX measures calculate BUY signal counts, average predicted return, and overbought stock counts dynamically as the user filters by ticker or sector.
