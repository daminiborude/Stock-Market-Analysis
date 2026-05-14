# model.py
# ─────────────────────────────────────────────────────────────
# PURPOSE: AI price prediction using LSTM neural network.
#
# WHY LSTM for stock prediction?
#   - LSTM (Long Short-Term Memory) is a type of RNN
#   - Stock prices are sequences → LSTM captures temporal patterns
#   - "Remembers" relevant past prices via hidden state
#   - Better than simple regression for time-series data
#
# Model Pipeline:
#   1. Prepare sliding window sequences (last 60 days → next day)
#   2. Scale prices to [0, 1] (required for neural networks)
#   3. Train LSTM → predict next day close price
#   4. Forecast next 7 days recursively
#   5. Generate BUY / SELL / HOLD signal
#   6. Save model per ticker
# ─────────────────────────────────────────────────────────────
import os
import json 
import logging
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

from config import (
    SEQUENCE_LEN, PREDICT_DAYS, TEST_SPLIT,
    EPOCHS, BATCH_SIZE, RANDOM_STATE,
    MODEL_DIR, EXPORT_DIR,
    BUY_THRESHOLD, SELL_THRESHOLD
)

log     = logging.getLogger(__name__)
IMG_DIR = os.path.join(EXPORT_DIR, "model")
os.makedirs(IMG_DIR, exist_ok=True)


# ═══════════════════════════════════════════════════════════════
#  LSTM MODEL CLASS
# ═══════════════════════════════════════════════════════════════

class LSTMStockPredictor:
    """
    LSTM-based stock price predictor.
    One model per stock ticker — each stock has its own patterns.
    """

    def __init__(self, ticker: str):
        self.ticker  = ticker
        self.model   = None
        self.scaler  = MinMaxScaler(feature_range=(0, 1))
        self.is_trained = False

    # ── Prepare sequences ─────────────────────────────────────
    def _prepare_sequences(self, prices: np.ndarray) -> tuple:
        """
        Create (X, y) pairs using sliding window.

        Example with SEQUENCE_LEN=3:
        prices = [10, 11, 12, 13, 14]
        X = [[10,11,12], [11,12,13]]   → shape (2, 3, 1)
        y = [13, 14]                   → shape (2,)

        WHY sliding window?
        → Gives the LSTM a "context window" of past prices
          to understand the recent trend before predicting.
        """
        X, y = [], []
        for i in range(SEQUENCE_LEN, len(prices)):
            X.append(prices[i - SEQUENCE_LEN:i, 0])
            y.append(prices[i, 0])
        return np.array(X), np.array(y)

    # ── Build LSTM architecture ───────────────────────────────
    def _build_model(self) -> "Sequential":
        """
        LSTM architecture:
        Input → LSTM(128) → Dropout(0.2) → LSTM(64) → Dense(1)

        WHY two LSTM layers?
        → First layer captures short-term patterns
        → Second layer abstracts longer-term dependencies
        Dropout prevents overfitting (memorising training data).
        """
        try:
            from tensorflow.keras.models import Sequential
            from tensorflow.keras.layers import LSTM, Dense, Dropout
            from tensorflow.keras.optimizers import Adam
            from tensorflow.keras.callbacks import EarlyStopping

            model = Sequential([
                LSTM(128, return_sequences=True,
                     input_shape=(SEQUENCE_LEN, 1)),
                Dropout(0.2),
                LSTM(64, return_sequences=False),
                Dropout(0.2),
                Dense(32, activation="relu"),
                Dense(1),
            ])
            model.compile(optimizer=Adam(learning_rate=0.001), loss="mse")
            return model
        except ImportError:
            log.warning("TensorFlow not available. Using XGBoost fallback.")
            return None

    # ── Train ─────────────────────────────────────────────────
    def train(self, df: pd.DataFrame) -> dict:
        """
        Train LSTM on historical close prices.
        Falls back to XGBoost if TensorFlow unavailable.
        """
        prices = df["close_price"].values.reshape(-1, 1)

        # Scale prices to [0,1] — neural networks need small values
        scaled = self.scaler.fit_transform(prices)

        X, y   = self._prepare_sequences(scaled)

        # Train/test split (no shuffling — order matters for time series)
        split  = int(len(X) * (1 - TEST_SPLIT))
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]

        # Reshape for LSTM: (samples, timesteps, features)
        X_train = X_train.reshape(-1, SEQUENCE_LEN, 1)
        X_test  = X_test.reshape(-1, SEQUENCE_LEN, 1)

        log.info(f"{self.ticker}: Training LSTM — {X_train.shape[0]} train, "
                 f"{X_test.shape[0]} test samples")

        model = self._build_model()
        metrics = {}

        if model is not None:
            # ── LSTM training ─────────────────────────────────
            try:
                from tensorflow.keras.callbacks import EarlyStopping
                es = EarlyStopping(monitor="val_loss", patience=8,
                                   restore_best_weights=True)
                history = model.fit(
                    X_train, y_train,
                    validation_data = (X_test, y_test),
                    epochs          = EPOCHS,
                    batch_size      = BATCH_SIZE,
                    callbacks       = [es],
                    verbose         = 0,
                )
                self.model       = model
                self.model_type  = "LSTM"

                # Evaluate
                y_pred_scaled = model.predict(X_test, verbose=0)
                y_pred = self.scaler.inverse_transform(y_pred_scaled)
                y_true = self.scaler.inverse_transform(y_test.reshape(-1, 1))

                metrics = self._compute_metrics(y_true, y_pred)
                self._plot_training_history(history.history, self.ticker)
                log.info(f"{self.ticker}: LSTM trained — RMSE={metrics['rmse']:.2f}")

            except Exception as e:
                log.warning(f"LSTM failed: {e}. Using XGBoost.")
                model = None

        if model is None:
            # ── XGBoost fallback ──────────────────────────────
            metrics = self._train_xgboost(X_train, y_train, X_test, y_test)

        self.is_trained = True
        self._save_model()

        # Plot predictions vs actual
        self._plot_prediction(df, X_test, y_test)

        return metrics

    def _train_xgboost(self, X_tr, y_tr, X_te, y_te) -> dict:
        """XGBoost fallback — flattens sequences to 2D."""
        from xgboost import XGBRegressor
        X_tr_2d = X_tr.reshape(X_tr.shape[0], -1)
        X_te_2d = X_te.reshape(X_te.shape[0], -1)
        model   = XGBRegressor(n_estimators=200, max_depth=5,
                               learning_rate=0.05, random_state=RANDOM_STATE)
        model.fit(X_tr_2d, y_tr)
        self.model     = model
        self.model_type = "XGBoost"
        y_pred_scaled  = model.predict(X_te_2d).reshape(-1, 1)
        y_pred = self.scaler.inverse_transform(y_pred_scaled)
        y_true = self.scaler.inverse_transform(y_te.reshape(-1, 1))
        return self._compute_metrics(y_true, y_pred)

    # ── Predict next N days ───────────────────────────────────
    def predict_next(self, df: pd.DataFrame, n_days: int = PREDICT_DAYS) -> dict:
        """
        Forecast next N days recursively.

        Recursive forecasting:
        → Predict day 1 using last 60 real prices
        → Append predicted price, drop oldest
        → Predict day 2 using 59 real + 1 predicted
        → ... and so on

        WHY recursive?
        → We don't have future prices — must use own predictions as input.
        """
        if not self.is_trained:
            self.load_model()

        prices = df["close_price"].values.reshape(-1, 1)
        scaled = self.scaler.transform(prices)

        current_seq = scaled[-SEQUENCE_LEN:].flatten().tolist()
        predictions = []

        for _ in range(n_days):
            seq    = np.array(current_seq[-SEQUENCE_LEN:])
            if self.model_type == "LSTM":
                seq_in = seq.reshape(1, SEQUENCE_LEN, 1)
                pred   = self.model.predict(seq_in, verbose=0)[0][0]
            else:
                seq_in = seq.reshape(1, -1)
                pred   = float(self.model.predict(seq_in)[0])
            predictions.append(pred)
            current_seq.append(pred)

        # Inverse scale predictions
        pred_prices = self.scaler.inverse_transform(
            np.array(predictions).reshape(-1, 1)
        ).flatten()

        current_price = float(prices[-1][0])
        next_day      = float(pred_prices[0])
        change_pct    = float((next_day - current_price) / current_price * 100)

        # Signal
        if change_pct >= BUY_THRESHOLD:
            signal = "BUY"
        elif change_pct <= SELL_THRESHOLD:
            signal = "SELL"
        else:
            signal = "HOLD"

        # Confidence: inverse of prediction variance
        pred_variance = float(np.std(pred_prices))
        confidence    = max(0.0, min(1.0, 1 - pred_variance / current_price))

        return {
            "ticker"          : self.ticker,
            "current_price"   : round(current_price, 2),
            "predicted_price" : round(next_day, 2),
            "predicted_7d"    : json.dumps([float(round(p, 2)) for p in pred_prices]),
            "price_change_pct": round(change_pct, 2),
            "signal"          : signal,
            "confidence"      : round(confidence, 4),
        }

    # ── Metrics ───────────────────────────────────────────────
    def _compute_metrics(self, y_true, y_pred) -> dict:
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        mae  = float(mean_absolute_error(y_true, y_pred))
        mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)
        print(f"  {self.ticker} → RMSE: ${rmse:.2f}  MAE: ${mae:.2f}  MAPE: {mape:.1f}%")
        return {"rmse": rmse, "mae": mae, "mape": mape}

    # ── Charts ────────────────────────────────────────────────
    def _plot_prediction(self, df: pd.DataFrame, X_test, y_test):
        """Actual vs predicted prices on test set."""
        try:
            if self.model_type == "LSTM":
                X_in = X_test.reshape(-1, SEQUENCE_LEN, 1)
                y_pred_s = self.model.predict(X_in, verbose=0)
            else:
                X_in = X_test.reshape(X_test.shape[0], -1)
                y_pred_s = self.model.predict(X_in).reshape(-1, 1)

            y_pred = self.scaler.inverse_transform(y_pred_s).flatten()
            y_true = self.scaler.inverse_transform(
                y_test.reshape(-1, 1)).flatten()

            plt.figure(figsize=(12, 5))
            plt.plot(y_true, label="Actual Price", color="#1a73e8", linewidth=1.8)
            plt.plot(y_pred, label="Predicted Price", color="#E24B4A",
                     linewidth=1.8, linestyle="--")
            plt.title(f"{self.ticker} — Actual vs Predicted (Test Set)", fontsize=13)
            plt.xlabel("Trading Days")
            plt.ylabel("Price ($)")
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(IMG_DIR, f"{self.ticker}_prediction.png"),
                        dpi=120)
            plt.close()
        except Exception as e:
            log.warning(f"Plot prediction failed for {self.ticker}: {e}")

    def _plot_training_history(self, history: dict, ticker: str):
        """Loss curve during LSTM training."""
        try:
            plt.figure(figsize=(8, 4))
            plt.plot(history["loss"],     label="Train Loss", color="#1a73e8")
            plt.plot(history["val_loss"], label="Val Loss",   color="#E24B4A")
            plt.title(f"{ticker} — LSTM Training Loss", fontsize=12)
            plt.xlabel("Epoch")
            plt.ylabel("MSE Loss")
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(IMG_DIR, f"{ticker}_loss.png"), dpi=120)
            plt.close()
        except Exception as e:
            log.warning(f"Training history plot failed: {e}")

    # ── Save / Load ───────────────────────────────────────────
    def _save_model(self):
        scaler_path = os.path.join(MODEL_DIR, f"{self.ticker}_scaler.pkl")
        joblib.dump(self.scaler, scaler_path)
        if self.model_type == "LSTM":
            model_path = os.path.join(MODEL_DIR, f"{self.ticker}_lstm.keras")
            self.model.save(model_path)
        else:
            model_path = os.path.join(MODEL_DIR, f"{self.ticker}_xgb.pkl")
            joblib.dump(self.model, model_path)
        joblib.dump(self.model_type,
                    os.path.join(MODEL_DIR, f"{self.ticker}_type.pkl"))
        log.info(f"Model saved for {self.ticker}")

    def load_model(self):
        scaler_path = os.path.join(MODEL_DIR, f"{self.ticker}_scaler.pkl")
        type_path   = os.path.join(MODEL_DIR, f"{self.ticker}_type.pkl")
        if not os.path.exists(scaler_path):
            raise FileNotFoundError(f"No model found for {self.ticker}")
        self.scaler     = joblib.load(scaler_path)
        self.model_type = joblib.load(type_path)
        if self.model_type == "LSTM":
            from tensorflow.keras.models import load_model
            self.model = load_model(
                os.path.join(MODEL_DIR, f"{self.ticker}_lstm.keras"))
        else:
            self.model = joblib.load(
                os.path.join(MODEL_DIR, f"{self.ticker}_xgb.pkl"))
        self.is_trained = True
