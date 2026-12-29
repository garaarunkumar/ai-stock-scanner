from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit
import streamlit as st

from core.config import STOCKS, SYMBOL_TO_SECTOR
from core.data_fetcher import (
    download_batch_history,
    get_nifty50_live_quotes,
)
from core.technicals import (
    add_session_vwap,
    calculate_atr,
    calculate_macd,
    calculate_rsi,
    calculate_score,
    vwap_scanner_state,
)


def _build_rf_features(df: pd.DataFrame) -> pd.DataFrame:
    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    volume = df["Volume"].astype(float) if "Volume" in df.columns else pd.Series(1.0, index=df.index)

    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    macd_line, macd_signal = calculate_macd(df)
    atr14 = calculate_atr(df, period=14)
    rsi14 = calculate_rsi(df, period=14)

    feat = pd.DataFrame(index=df.index)
    feat["ret_1d"] = close.pct_change(1)
    feat["ret_3d"] = close.pct_change(3)
    feat["ret_5d"] = close.pct_change(5)
    feat["ret_10d"] = close.pct_change(10)
    feat["ret_20d"] = close.pct_change(20)
    feat["ema20_dist"] = (close - ema20) / ema20.replace(0.0, np.nan)
    feat["ema50_dist"] = (close - ema50) / ema50.replace(0.0, np.nan)
    feat["ema_spread"] = (ema20 - ema50) / ema50.replace(0.0, np.nan)
    feat["macd_hist_pct"] = (macd_line - macd_signal) / close.replace(0.0, np.nan)
    feat["atr_pct"] = atr14 / close.replace(0.0, np.nan)
    feat["range_pct"] = (high - low) / close.replace(0.0, np.nan)
    feat["vol_ratio"] = volume / volume.rolling(20).mean().replace(0.0, np.nan)
    feat["rsi_14"] = rsi14
    return feat


@st.cache_data(ttl=86400, show_spinner=False)
def fit_cached_rf_return(
    symbol: str,
    close_tuple: tuple,
    open_tuple: tuple,
    high_tuple: tuple,
    low_tuple: tuple,
    vol_tuple: tuple,
    clip_ret: float = 0.05,
    n_estimators: int = 25,
    max_depth: int = 4,
    n_splits: int = 2,
    cache_epoch: int = 0,
) -> dict:
    _ = (symbol, cache_epoch)
    if len(close_tuple) < 60:
        return {"pred_ret": 0.0, "cv_mae_pct": None}

    df = pd.DataFrame(
        {
            "Open": open_tuple,
            "High": high_tuple,
            "Low": low_tuple,
            "Close": close_tuple,
            "Volume": vol_tuple,
        }
    )

    features = _build_rf_features(df)
    target_ret = df["Close"].shift(-1) / df["Close"] - 1.0

    train_mask = features.notna().all(axis=1) & target_ret.notna()
    X_train = features.loc[train_mask]
    y_train = target_ret.loc[train_mask]

    if len(X_train) < 40:
        return {"pred_ret": 0.0, "cv_mae_pct": None}

    latest_features = features.iloc[[-1]].ffill().bfill()

    cv_maes = []
    splits = min(n_splits, max(2, len(X_train) // 35))
    tscv = TimeSeriesSplit(n_splits=splits)

    for tr_idx, val_idx in tscv.split(X_train):
        fold_model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=5,
            n_jobs=1,
            random_state=42,
        )
        fold_model.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
        val_preds = np.clip(fold_model.predict(X_train.iloc[val_idx]), -clip_ret, clip_ret)
        cv_maes.append(mean_absolute_error(y_train.iloc[val_idx], val_preds) * 100.0)

    final_model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=5,
        n_jobs=1,
        random_state=42,
    )
    final_model.fit(X_train, y_train)

    raw_pred = float(final_model.predict(latest_features)[0])
    clipped_ret = float(np.clip(raw_pred, -clip_ret, clip_ret))

    return {
        "pred_ret": clipped_ret,
        "cv_mae_pct": round(float(np.mean(cv_maes)), 2) if cv_maes else None,
    }


def forecast_next_day_rf_details(
    df: pd.DataFrame,
    symbol: str = "STOCK",
    current_price: Optional[float] = None,
    cache_epoch: int = 0,
    n_estimators: int = 25,
    max_depth: int = 4,
    n_splits: int = 2,
) -> dict:
    if df is None or df.empty:
        px = float(current_price or 0.0)
        return {
            "forecast_price": round(px, 2) if px > 0 else np.nan,
            "pred_ret": np.nan,
            "cv_mae_pct": None,
        }

    clean = df.dropna(subset=["Open", "High", "Low", "Close"]).tail(100).copy()
    if len(clean) < 60:
        px = float(current_price or (clean["Close"].iloc[-1] if not clean.empty else 0.0))
        return {
            "forecast_price": round(px, 2) if px > 0 else np.nan,
            "pred_ret": np.nan,
            "cv_mae_pct": None,
        }

    vol_s = clean["Volume"] if "Volume" in clean.columns else pd.Series(1.0, index=clean.index)

    cached = fit_cached_rf_return(
        symbol=symbol,
        close_tuple=tuple(clean["Close"].astype(float).round(3)),
        open_tuple=tuple(clean["Open"].astype(float).round(3)),
        high_tuple=tuple(clean["High"].astype(float).round(3)),
        low_tuple=tuple(clean["Low"].astype(float).round(3)),
        vol_tuple=tuple(vol_s.astype(float).round(1)),
        n_estimators=n_estimators,
        max_depth=max_depth,
        n_splits=n_splits,
        cache_epoch=cache_epoch,
    )

    px = (
        float(current_price)
        if (current_price is not None and float(current_price) > 0)
        else float(clean["Close"].iloc[-1])
    )
    forecast_px = round(px * (1.0 + cached["pred_ret"]), 2)
    return {
        "forecast_price": forecast_px,
        "pred_ret": cached["pred_ret"],
        "cv_mae_pct": cached["cv_mae_pct"],
    }


@st.cache_data(ttl=120, show_spinner=False)
def scan_all_stocks(cache_epoch: int = 0, online_status: bool = True, compute_all_rf: bool = False):
    """Fast 50-stock scanner using live/historical online feeds and local disk cache fallback."""
    records = []
    stock_frames = {}
    batch_frames = download_batch_history(tuple(STOCKS), online_status=online_status)
    live_quotes = get_nifty50_live_quotes() if online_status else {}

    live_count = 0
    hist_count = 0
    offline_count = 0

    for sym in STOCKS:
        quote = live_quotes.get(sym)
        src_df = batch_frames.get(sym)
        if not isinstance(src_df, pd.DataFrame) or src_df.empty:
            continue

        df = src_df.copy()
        cache_source = df.attrs.get("data_source", "online_download")

        if quote:
            live_count += 1
        if cache_source == "offline_cache":
            offline_count += 1
            df.attrs["data_quality"] = "offline_cache"
        else:
            hist_count += 1
            df.attrs["data_quality"] = "historical"

        df["EMA20"] = df["Close"].astype(float).ewm(span=20, adjust=False).mean()
        df["EMA50"] = df["Close"].astype(float).ewm(span=50, adjust=False).mean()
        df["RSI"] = calculate_rsi(df)
        df["MACD"], df["Signal"] = calculate_macd(df)
        df = add_session_vwap(df)
        vwap_state = vwap_scanner_state(df)

        if quote:
            current_price = round(float(quote["price"]), 2)
            change_pct = round(float(quote["change_pct"]), 2)
        else:
            current_price = round(float(df["Close"].iloc[-1]), 2)
            prev_price = round(float(df["Close"].iloc[-2]), 2) if len(df) > 1 else current_price
            change_pct = round(((current_price - prev_price) / prev_price) * 100.0, 2) if prev_price else 0.0

        vol_series = df["Volume"].astype(float) if "Volume" in df.columns else pd.Series(0.0, index=df.index)
        last_vol = float(vol_series.iloc[-1]) if not vol_series.empty else 0.0
        avg_vol_20 = float(vol_series.tail(20).mean()) if len(vol_series) >= 1 else 0.0
        rel_vol = round(last_vol / avg_vol_20, 2) if avg_vol_20 > 0 else 1.0
        turnover_cr = round((current_price * last_vol) / 1e7, 2)

        if not compute_all_rf:
            predicted_price = np.nan
            pred_pct = np.nan
            mae_pct = np.nan
        else:
            rf_out = forecast_next_day_rf_details(
                df, symbol=sym, current_price=current_price, cache_epoch=cache_epoch
            )
            predicted_price = rf_out["forecast_price"]
            pred_pct = round(rf_out["pred_ret"] * 100.0, 2) if np.isfinite(rf_out["pred_ret"]) else np.nan
            mae_pct = rf_out["cv_mae_pct"] if rf_out["cv_mae_pct"] is not None else np.nan

        rsi_val = round(float(df["RSI"].iloc[-1]), 2)
        ema20_val = float(df["EMA20"].iloc[-1])
        ema50_val = float(df["EMA50"].iloc[-1])
        score = calculate_score(rsi_val, ema20_val, ema50_val)

        if score is None or not np.isfinite(score):
            signal = "N/A"
        elif score >= 70:
            signal = "BUY"
        elif score <= 20:
            signal = "SELL"
        else:
            signal = "HOLD"

        records.append(
            {
                "Stock": sym,
                "Sector": SYMBOL_TO_SECTOR.get(sym, "Other"),
                "Price": current_price,
                "Change %": change_pct,
                "Rel Vol": rel_vol,
                "Turnover (Cr)": turnover_cr,
                "Predicted": predicted_price,
                "Pred %": pred_pct,
                "MAE %": mae_pct,
                "RSI": rsi_val,
                "Score": score,
                "Signal": signal,
                "VWAP Regime": vwap_state["VWAP Regime"],
                "VWAP Dist %": vwap_state["VWAP Dist %"],
                "VWAP Slope": vwap_state["VWAP Slope"],
                "Data Quality": (
                    "OFFLINE CACHE - last saved candles"
                    if cache_source == "offline_cache"
                    else ("Live quote + historical candles" if quote else "Online historical candles")
                ),
            }
        )
        stock_frames[sym] = df

    status_mode = (
        f"Connection: {'ONLINE' if online_status else 'OFFLINE'} | "
        f"Online NSE: {live_count} | Online Yahoo: {hist_count} | "
        f"Offline cache: {offline_count}"
    )
    return pd.DataFrame(records), stock_frames, status_mode
