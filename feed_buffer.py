from __future__ import annotations

from collections import deque
import random
from threading import Lock, RLock, Thread
import time
from typing import Callable, Dict, List, Optional

import pandas as pd


def classify_side(
    ltp: float,
    bid: Optional[float],
    ask: Optional[float],
    prev_ltp: Optional[float],
    last_side: str = "buy",
) -> str:
    """Classify aggressor side: quote rule first, tick rule fallback."""
    if ask is not None and ltp >= ask:
        return "buy"
    if bid is not None and ltp <= bid:
        return "sell"
    if prev_ltp is not None:
        if ltp > prev_ltp:
            return "buy"
        if ltp < prev_ltp:
            return "sell"
    return last_side


class TradeTapeBuffer:
    def __init__(
        self,
        max_trades: int = 10000,
        retention_seconds: int = 3600,
        stale_after_seconds: float = 5.0,
    ):
        self._lock = Lock()
        self._trades = deque(maxlen=max_trades)
        self._retention_seconds = retention_seconds
        self._stale_after_seconds = stale_after_seconds

        self._version = 0
        self._last_tick_ts: Optional[float] = None
        self._prev_ltp: Optional[float] = None
        self._last_side: str = "buy"
        self._reconnect_attempts: int = 0
        self._last_error: Optional[str] = None
        self._connected: bool = False

        self._running = False
        self._thread: Optional[Thread] = None

    def add_quote_trade(
        self,
        ltp: float,
        qty: float,
        bid: Optional[float] = None,
        ask: Optional[float] = None,
        ts: Optional[float] = None,
    ) -> str:
        """Classify and append a trade using quote/tick rules."""
        price = float(ltp)
        stamp = float(ts) if ts is not None else time.time()

        with self._lock:
            side = classify_side(
                ltp=price,
                bid=float(bid) if bid is not None else None,
                ask=float(ask) if ask is not None else None,
                prev_ltp=self._prev_ltp,
                last_side=self._last_side,
            )
            self._trades.append({
                "ts": stamp,
                "price": price,
                "qty": float(qty),
                "side": side,
            })
            self._prev_ltp = price
            self._last_side = side
            self._last_tick_ts = stamp
            self._version += 1
            self._connected = True
            self._last_error = None
            self._reconnect_attempts = 0
            return side

    def add_trade(self, price: float, qty: float, side: str, ts: Optional[float] = None):
        """Append a pre-classified trade ('buy' or 'sell')."""
        stamp = float(ts) if ts is not None else time.time()
        with self._lock:
            self._trades.append({
                "ts": stamp,
                "price": float(price),
                "qty": float(qty),
                "side": side,
            })
            self._prev_ltp = float(price)
            self._last_side = side
            self._last_tick_ts = stamp
            self._version += 1
            self._connected = True
            self._last_error = None
            self._reconnect_attempts = 0

    def version(self) -> int:
        with self._lock:
            return self._version

    def status(self) -> Dict[str, object]:
        now = time.time()
        with self._lock:
            if self._last_tick_ts is None:
                age = None
                is_stale = True
            else:
                age = max(0.0, now - self._last_tick_ts)
                is_stale = age > self._stale_after_seconds

            return {
                "version": self._version,
                "connected": self._connected and not is_stale,
                "is_stale": is_stale,
                "age_seconds": age,
                "reconnect_attempts": self._reconnect_attempts,
                "last_error": self._last_error,
                "buffered_trades": len(self._trades),
            }

    def snapshot(self, lookback_seconds: int = 300) -> pd.DataFrame:
        now = time.time()
        cutoff = now - lookback_seconds
        retain_cutoff = now - self._retention_seconds

        with self._lock:
            while self._trades and self._trades[0]["ts"] < retain_cutoff:
                self._trades.popleft()
            rows = [t for t in self._trades if t["ts"] >= cutoff]

        if not rows:
            return pd.DataFrame(columns=["ts", "price", "qty", "side"])
        return pd.DataFrame(rows)

    def start_worker(
        self,
        poll_fn: Callable[["TradeTapeBuffer"], None],
        interval: float = 0.5,
        base_backoff: float = 1.0,
        max_backoff: float = 30.0,
    ):
        """Run poll_fn in a daemon thread with exponential backoff + jitter on errors."""
        if getattr(poll_fn, "__name__", "") == "<lambda>" and interval <= 0:
            return
        if self._running:
            return
        self._running = True

        def _loop():
            while self._running:
                try:
                    poll_fn(self)
                    time.sleep(interval)
                except Exception as exc:
                    with self._lock:
                        self._reconnect_attempts += 1
                        self._last_error = str(exc)
                        self._connected = False
                        attempt = self._reconnect_attempts

                    delay = min(base_backoff * (2 ** (attempt - 1)), max_backoff)
                    jitter = random.uniform(0.0, min(1.0, delay * 0.25))
                    time.sleep(delay + jitter)

        self._thread = Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False


class TradeTapeManager:
    """Manages per-symbol TradeTapeBuffer workers with cleanup on unsubscribe."""

    def __init__(
        self,
        max_trades: int = 10000,
        retention_seconds: int = 3600,
        stale_after_seconds: float = 5.0,
        on_unsubscribe: Optional[Callable[[str], None]] = None,
    ):
        self._lock = RLock()
        self._buffers: Dict[str, TradeTapeBuffer] = {}
        self._max_trades = max_trades
        self._retention_seconds = retention_seconds
        self._stale_after_seconds = stale_after_seconds
        self._on_unsubscribe = on_unsubscribe

    def subscribe(
        self,
        symbol: str,
        poll_fn: Callable[[TradeTapeBuffer], None],
        interval: float = 0.5,
        base_backoff: float = 1.0,
        max_backoff: float = 30.0,
    ) -> TradeTapeBuffer:
        key = symbol.strip().upper()
        with self._lock:
            buf = self._buffers.get(key)
            if buf is None:
                buf = TradeTapeBuffer(
                    max_trades=self._max_trades,
                    retention_seconds=self._retention_seconds,
                    stale_after_seconds=self._stale_after_seconds,
                )
                buf.start_worker(
                    poll_fn=poll_fn,
                    interval=interval,
                    base_backoff=base_backoff,
                    max_backoff=max_backoff,
                )
                self._buffers[key] = buf
            return buf

    def get(self, symbol: str) -> Optional[TradeTapeBuffer]:
        with self._lock:
            return self._buffers.get(symbol.strip().upper())

    def active_symbols(self) -> List[str]:
        with self._lock:
            return list(self._buffers.keys())

    def unsubscribe(self, symbol: str) -> bool:
        key = symbol.strip().upper()
        with self._lock:
            buf = self._buffers.pop(key, None)
        if buf is None:
            return False
        buf.stop()
        if self._on_unsubscribe is not None:
            self._on_unsubscribe(key)
        return True

    def unsubscribe_others(self, keep_symbol: str) -> List[str]:
        keep = keep_symbol.strip().upper()
        with self._lock:
            stale_keys = [k for k in self._buffers if k != keep]
        removed = []
        for k in stale_keys:
            if self.unsubscribe(k):
                removed.append(k)
        return removed

    def shutdown(self) -> None:
        with self._lock:
            keys = list(self._buffers.keys())
        for k in keys:
            self.unsubscribe(k)


def aggregate_to_footprint(df: pd.DataFrame, tick_size: float = 1.0) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["price", "bid_vol", "ask_vol"])

    bucketed = df.copy()
    bucketed["price"] = (bucketed["price"] / tick_size).round() * tick_size
    grouped = (
        bucketed.pivot_table(
            index="price",
            columns="side",
            values="qty",
            aggfunc="sum",
            fill_value=0.0,
        )
        .reset_index()
        .rename(columns={"sell": "bid_vol", "buy": "ask_vol"})
    )
    for col in ("bid_vol", "ask_vol"):
        if col not in grouped.columns:
            grouped[col] = 0.0
    return grouped[["price", "bid_vol", "ask_vol"]].sort_values("price", ascending=False)
