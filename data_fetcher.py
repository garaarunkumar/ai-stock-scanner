from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
import pickle
import socket
from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

from core.config import DATA_CACHE_DIR, IST, NSE_COOKIE_DIR

try:
    from nse import NSE
    HAS_NSE = True
except ImportError:
    NSE = None
    HAS_NSE = False


@st.cache_data(ttl=30, show_spinner=False)
def check_internet_connection() -> bool:
    """Fast connectivity probe to Yahoo Finance endpoint."""
    try:
        with socket.create_connection(("query1.finance.yahoo.com", 443), timeout=1.5):
            return True
    except OSError:
        return False


def _market_cache_path(kind: str, key: str) -> Path:
    safe_key = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in key)
    return DATA_CACHE_DIR / f"{kind}_{safe_key}.pkl"


def save_market_cache(kind: str, key: str, value) -> None:
    """Persist non-empty market data to disk for offline resilience."""
    if value is None or (isinstance(value, pd.DataFrame) and value.empty):
        return
    if isinstance(value, dict) and not value:
        return
    try:
        DATA_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path = _market_cache_path(kind, key)
        temp_path = path.with_suffix(path.suffix + ".tmp")
        with temp_path.open("wb") as handle:
            pickle.dump(
                {"saved_at": datetime.now(IST).isoformat(), "value": value},
                handle,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        temp_path.replace(path)
    except Exception:
        pass


def load_market_cache(kind: str, key: str):
    path = _market_cache_path(kind, key)
    try:
        with path.open("rb") as handle:
            payload = pickle.load(handle)
        if isinstance(payload, dict) and "value" in payload:
            return payload["value"], payload.get("saved_at")
    except Exception:
        pass
    return None, None


@st.cache_resource
def get_nse_client():
    if not HAS_NSE or NSE is None:
        return None
    NSE_COOKIE_DIR.mkdir(parents=True, exist_ok=True)
    try:
        return NSE(download_folder=NSE_COOKIE_DIR)
    except TypeError:
        return NSE()


@st.cache_data(ttl=60, show_spinner=False)
def fetch_all_nifty50_quotes() -> dict[str, dict]:
    """Fetches exact live quotes for NIFTY 50 stocks via NSE if available."""
    quotes: dict[str, dict] = {}
    if not HAS_NSE:
        return quotes

    try:
        nse = get_nse_client()
        if nse is None:
            return quotes
        payload = nse.list_equity_stocks_by_index("NIFTY 50")
        rows = (
            payload.get("data", [])
            if isinstance(payload, dict)
            else (payload if isinstance(payload, list) else [])
        )
        for row in rows:
            if not isinstance(row, dict):
                continue
            raw_sym = str(row.get("symbol", "")).strip().upper()
            if not raw_sym or raw_sym in {"NIFTY 50", "NIFTY50"}:
                continue
            sym = f"{raw_sym}.NS"
            ltp = float(row.get("lastPrice") or row.get("ltp") or 0.0)
            if ltp <= 0:
                continue
            quotes[sym] = {
                "price": ltp,
                "open": float(row.get("open") or ltp),
                "high": float(row.get("dayHigh") or row.get("high") or ltp),
                "low": float(row.get("dayLow") or row.get("low") or ltp),
                "prev_close": float(row.get("previousClose") or ltp),
                "change_pct": float(row.get("pChange") or 0.0),
                "source": "Live NSE Index Feed (Exact)",
            }
    except Exception:
        pass
    return quotes


def get_nifty50_live_quotes(symbol: Optional[str] = None):
    all_quotes = fetch_all_nifty50_quotes()
    if symbol is None:
        return all_quotes
    return all_quotes.get(symbol)


def _normalize_index_ist(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    idx = pd.to_datetime(out.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_convert("Asia/Kolkata").tz_localize(None)
    out.index = idx
    return out.sort_index()


def _extract_ohlcv(sub: pd.DataFrame) -> pd.DataFrame:
    if sub is None or sub.empty:
        return pd.DataFrame()
    df = sub.copy()
    if isinstance(df.columns, pd.MultiIndex):
        lvl0 = [str(c) for c in df.columns.get_level_values(0)]
        if "Close" in lvl0 or "Open" in lvl0:
            df.columns = df.columns.get_level_values(0)
        else:
            df.columns = df.columns.get_level_values(-1)
    needed = ["Open", "High", "Low", "Close", "Volume"]
    if not all(col in df.columns for col in needed):
        return pd.DataFrame()
    clean = df[needed].dropna(subset=["Open", "High", "Low", "Close"])
    if clean.empty:
        return pd.DataFrame()
    clean = clean.copy()
    clean["Volume"] = clean["Volume"].fillna(0)
    return _normalize_index_ist(clean)


def _fetch_single_symbol(sym: str) -> tuple[str, pd.DataFrame]:
    try:
        single = yf.Ticker(sym).history(period="6mo", interval="1d", auto_adjust=False)
        return sym, _extract_ohlcv(single)
    except Exception:
        return sym, pd.DataFrame()


@st.cache_data(ttl=300, show_spinner=False)
def _cached_online_batch(symbols: tuple[str, ...]) -> dict[str, pd.DataFrame]:
    """Downloads 6mo daily OHLCV history with capped thread concurrency to avoid Yahoo 429 blocks."""
    frames: dict[str, pd.DataFrame] = {}
    if not symbols:
        return frames

    try:
        raw = yf.download(
            list(symbols),
            period="6mo",
            interval="1d",
            group_by="ticker",
            auto_adjust=False,
            threads=4,
            progress=False,
        )
        if raw is not None and not raw.empty:
            if isinstance(raw.columns, pd.MultiIndex):
                lvl0_vals = set(raw.columns.get_level_values(0))
                lvl1_vals = set(raw.columns.get_level_values(1))
                for sym in symbols:
                    try:
                        if sym in lvl0_vals:
                            clean = _extract_ohlcv(raw[sym])
                        elif sym in lvl1_vals:
                            clean = _extract_ohlcv(raw.xs(sym, level=1, axis=1))
                        else:
                            clean = pd.DataFrame()
                        if not clean.empty:
                            frames[sym] = clean
                    except Exception:
                        continue
            else:
                clean = _extract_ohlcv(raw)
                if not clean.empty and len(symbols) == 1:
                    frames[symbols[0]] = clean
    except Exception:
        pass

    missing = [s for s in symbols if s not in frames]
    if missing and len(missing) <= 20:
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(_fetch_single_symbol, sym) for sym in missing]
            for fut in as_completed(futures):
                sym, clean = fut.result()
                if not clean.empty:
                    frames[sym] = clean

    return frames


def download_batch_history(
    symbols: tuple[str, ...],
    online_status: bool = True,
) -> dict[str, pd.DataFrame]:
    """Fetches 6mo daily OHLCV history online when available, falling back to local disk cache."""
    frames: dict[str, pd.DataFrame] = {}
    sym_tuple = tuple(symbols)

    if online_status and sym_tuple:
        fresh = _cached_online_batch(sym_tuple)
        if not fresh:
            _cached_online_batch.clear()
        else:
            save_market_cache("daily_bundle", "nifty50_all", fresh)
            for sym, frame in fresh.items():
                if isinstance(frame, pd.DataFrame) and not frame.empty:
                    out = frame.copy()
                    out.attrs["data_source"] = "online_download"
                    frames[sym] = out
                    save_market_cache("daily", sym, out)

    missing_after_net = [s for s in sym_tuple if s not in frames or frames[s].empty]
    if missing_after_net:
        bundle, bundle_saved_at = load_market_cache("daily_bundle", "nifty50_all")
        for sym in missing_after_net:
            cached_frame = bundle.get(sym) if isinstance(bundle, dict) else None
            cached_at = bundle_saved_at
            if not isinstance(cached_frame, pd.DataFrame) or cached_frame.empty:
                cached_frame, cached_at = load_market_cache("daily", sym)
            if isinstance(cached_frame, pd.DataFrame) and not cached_frame.empty:
                out = cached_frame.copy()
                out.attrs["data_source"] = "offline_cache"
                out.attrs["cache_saved_at"] = cached_at
                frames[sym] = out

    return frames


@st.cache_data(ttl=120, show_spinner=False)
def _cached_chart_fetch(symbol: str, period: str, interval: str) -> pd.DataFrame:
    try:
        hist = yf.Ticker(symbol).history(period=period, interval=interval, auto_adjust=False)
        clean = _extract_ohlcv(hist)
        if clean.empty:
            fallback_hist = yf.download(
                symbol,
                period=period,
                interval=interval,
                progress=False,
                auto_adjust=False,
                threads=False,
            )
            clean = _extract_ohlcv(fallback_hist)
        return clean
    except Exception:
        return pd.DataFrame()


def fetch_chart_timeframe_df(
    symbol: str,
    timeframe: str = "1D",
    online_status: bool = True,
) -> pd.DataFrame:
    """Fetches 15m, 1h, 4h (via 1h resampling), or 1D OHLCV bars normalized to IST."""
    tf_map = {
        "15m": ("5d", "15m"),
        "1h": ("1mo", "60m"),
        "4h": ("2mo", "60m"),
        "1D": ("6mo", "1d"),
    }
    period, interval = tf_map.get(timeframe, ("6mo", "1d"))

    def _load_cached() -> pd.DataFrame:
        cached_frame, cached_at = load_market_cache(f"chart_{timeframe}", symbol)
        if (not isinstance(cached_frame, pd.DataFrame) or cached_frame.empty) and timeframe == "1D":
            cached_frame, cached_at = load_market_cache("daily", symbol)
        if isinstance(cached_frame, pd.DataFrame) and not cached_frame.empty:
            out = cached_frame.copy()
            out["EMA20"] = out["Close"].ewm(span=20, adjust=False).mean()
            out["EMA50"] = out["Close"].ewm(span=50, adjust=False).mean()
            out.attrs["data_source"] = "offline_cache"
            out.attrs["cache_saved_at"] = cached_at
            return out
        return pd.DataFrame()

    if not online_status:
        return _load_cached()

    clean = _cached_chart_fetch(symbol, period, interval)
    if clean is None or clean.empty:
        _cached_chart_fetch.clear()
        return _load_cached()

    out = clean.copy()
    if timeframe == "4h":
        out = (
            out.resample("4h", origin="start_day", offset="9h15min")
            .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
            .dropna(subset=["Open", "High", "Low", "Close"])
        )
        if out.empty:
            return _load_cached()

    out["EMA20"] = out["Close"].ewm(span=20, adjust=False).mean()
    out["EMA50"] = out["Close"].ewm(span=50, adjust=False).mean()
    out.attrs["data_source"] = "online_download"
    save_market_cache(f"chart_{timeframe}", symbol, out)
    return out