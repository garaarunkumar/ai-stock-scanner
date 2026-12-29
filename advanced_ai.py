import numpy as np
import pandas as pd
import yfinance as yf
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from textblob import TextBlob

FEATURES = ["RSI", "MACD", "MACD_signal", "EMA20_ratio", "EMA50_ratio", "SMA200_ratio", "BB_position", "ATR_ratio", "Return1", "Return5", "Volume_ratio"]

@st.cache_data(ttl=900)
def fetch(ticker, period):
    df = yf.download(ticker, period=period, interval="1d", auto_adjust=True, multi_level_index=False, progress=False)
    if df.empty:
        raise ValueError("No market data returned. Check ticker or try again later.")
    return df.sort_index().dropna(subset=["Open", "High", "Low", "Close"]).copy()


def indicators(df):
    d = df.copy()
    c = d["Close"]
    d["EMA20"] = c.ewm(span=20, adjust=False).mean()
    d["EMA50"] = c.ewm(span=50, adjust=False).mean()
    d["SMA200"] = c.rolling(200).mean()
    delta = c.diff()
    up = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = up / down.replace(0, np.nan)
    d["RSI"] = (100 - 100 / (1 + rs)).fillna(50)
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    d["MACD"] = ema12 - ema26
    d["MACD_signal"] = d["MACD"].ewm(span=9, adjust=False).mean()
    mid = c.rolling(20).mean()
    sd = c.rolling(20).std()
    d["BB_upper"] = mid + 2 * sd
    d["BB_lower"] = mid - 2 * sd
    d["BB_position"] = (c - d["BB_lower"]) / (d["BB_upper"] - d["BB_lower"]).replace(0, np.nan)
    prev = c.shift(1)
    tr = pd.concat([(d["High"]-d["Low"]), (d["High"]-prev).abs(), (d["Low"]-prev).abs()], axis=1).max(axis=1)
    d["ATR"] = tr.ewm(alpha=1/14, adjust=False).mean()
    d["ATR_ratio"] = d["ATR"] / c
    for n in (20, 50, 200):
        d[f"{'SMA' if n == 200 else 'EMA'}{n}_ratio"] = c / d[f"{'SMA' if n == 200 else 'EMA'}{n}"] - 1
    d["Return1"] = c.pct_change()
    d["Return5"] = c.pct_change(5)
    d["Volume_ratio"] = d["Volume"] / d["Volume"].rolling(20).mean().replace(0, np.nan)
    return d.replace([np.inf, -np.inf], np.nan)


def predict(d):
    # A label at time t is known only after t+1 closes.
    work = d.dropna(subset=FEATURES).copy()
    if len(work) < 260:
        raise ValueError("Insufficient history after indicators. Choose 5y or 10y.")
    labelled = work.iloc[:-1].copy()
    labelled["target"] = (work["Close"].shift(-1).iloc[:-1] > labelled["Close"]).astype(int)
    split = int(len(labelled) * 0.8)
    # Purge final training row: its label uses the first test day's close.
    train, test = labelled.iloc[:split-1], labelled.iloc[split:]
    if len(train) < 100 or len(test) < 20 or train["target"].nunique() < 2:
        raise ValueError("Not enough balanced historical observations for training/testing.")
    model = RandomForestClassifier(n_estimators=250, max_depth=5, min_samples_leaf=8, random_state=42, n_jobs=-1)
    model.fit(train[FEATURES], train["target"])
    yhat = model.predict(test[FEATURES])
    metrics = {"Accuracy": accuracy_score(test["target"], yhat), "Balanced accuracy": balanced_accuracy_score(test["target"], yhat), "Test observations": len(test)}
    # Refit on all labels known at the latest close; latest row has no label.
    model.fit(labelled[FEATURES], labelled["target"])
    p_up = float(model.predict_proba(work[FEATURES].tail(1))[0, list(model.classes_).index(1)])
    return p_up, metrics


def signal(d, probability, sentiment):
    last = d.iloc[-1]
    bullish = last["Close"] > last["EMA50"] and last["MACD"] > last["MACD_signal"] and last["RSI"] < 75
    bearish = last["Close"] < last["EMA50"] and last["MACD"] < last["MACD_signal"] and last["RSI"] > 25
    if probability >= 0.60 and bullish and sentiment >= -0.15:
        return "BUY (research signal)"
    if probability <= 0.40 and bearish and sentiment <= 0.15:
        return "SELL (research signal)"
    return "HOLD / NEUTRAL"


