from __future__ import annotations

from dataclasses import dataclass
import json
import random
import threading
import time
from typing import Any, Callable, Dict, Optional, Set

from core.feed_buffer import TradeTapeBuffer, TradeTapeManager


@dataclass
class QuoteTick:
    symbol: str
    ltp: float
    qty: float
    bid: Optional[float] = None
    ask: Optional[float] = None
    ts: Optional[float] = None


class MultiplexedBrokerWSAdapter:
    """Single-socket WebSocket adapter with debounced batched subscriptions."""

    def __init__(
        self,
        url: str,
        manager: TradeTapeManager,
        auth_token: Optional[str] = None,
        parse_msg: Optional[Callable[[str], Optional[QuoteTick]]] = None,
        base_backoff: float = 1.0,
        max_backoff: float = 30.0,
        ping_interval: int = 20,
        ping_timeout: int = 10,
        debounce_seconds: float = 0.15,
    ) -> None:
        self.url = url
        self.manager = manager
        self.auth_token = auth_token
        self.parse_msg = parse_msg or self._default_parser
        self.base_backoff = base_backoff
        self.max_backoff = max_backoff
        self.ping_interval = ping_interval
        self.ping_timeout = ping_timeout
        self.debounce_seconds = debounce_seconds

        self._lock = threading.RLock()
        self._ref_counts: Dict[str, int] = {}
        self._sent_symbols: Set[str] = set()
        self._pending_dirty = False
        self._flush_due_ts: float = 0.0
        self._flush_timer: Optional[threading.Timer] = None

        self._ws: Any = None
        self._connected = False
        self._reconnect_attempts = 0
        self._last_error: Optional[str] = None
        self._last_msg_ts: Optional[float] = None

        self._stop_event = threading.Event()
        self._wakeup_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None

    @staticmethod
    def _default_parser(raw: str) -> Optional[QuoteTick]:
        data = json.loads(raw)
        if data.get("type") != "tick":
            return None
        return QuoteTick(
            symbol=str(data["symbol"]).strip().upper(),
            ltp=float(data["ltp"]),
            qty=float(data.get("qty", 1.0)),
            bid=float(data["bid"]) if data.get("bid") is not None else None,
            ask=float(data["ask"]) if data.get("ask") is not None else None,
            ts=float(data["ts"]) if data.get("ts") is not None else None,
        )

    def _schedule_flush_locked(self, delay: Optional[float] = None) -> None:
        if self._stop_event.is_set():
            return
        wait = self.debounce_seconds if delay is None else max(0.0, delay)
        self._pending_dirty = True
        self._flush_due_ts = time.monotonic() + wait

        if self._flush_timer is not None:
            self._flush_timer.cancel()

        timer = threading.Timer(wait, self._flush_subscriptions)
        timer.name = "broker-ws-sub-debounce"
        timer.daemon = True
        self._flush_timer = timer
        timer.start()

    def _flush_subscriptions(self) -> None:
        """Reconcile desired vs. sent symbols and emit batched frames."""
        with self._lock:
            if self._stop_event.is_set():
                return
            now = time.monotonic()
            if not self._pending_dirty:
                return
            if now < self._flush_due_ts:
                self._schedule_flush_locked(self._flush_due_ts - now)
                return

            if not self._connected or self._ws is None:
                self._flush_timer = None
                return

            desired = set(self._ref_counts.keys())
            to_unsub = sorted(self._sent_symbols - desired)
            to_sub = sorted(desired - self._sent_symbols)
            ws = self._ws
            self._flush_timer = None

        sent_ok = True
        if to_unsub:
            try:
                ws.send(json.dumps({"action": "unsubscribe", "symbols": to_unsub}))
            except Exception as exc:
                sent_ok = False
                with self._lock:
                    self._last_error = str(exc)
                    self._connected = False

        if sent_ok and to_sub:
            try:
                ws.send(json.dumps({"action": "subscribe", "symbols": to_sub}))
            except Exception as exc:
                sent_ok = False
                with self._lock:
                    self._last_error = str(exc)
                    self._connected = False

        with self._lock:
            if sent_ok:
                self._sent_symbols = set(self._ref_counts.keys())
                self._pending_dirty = False
            else:
                self._pending_dirty = True

    def _ensure_worker_started(self) -> None:
        with self._lock:
            if self._worker_thread is not None and self._worker_thread.is_alive():
                return
            self._stop_event.clear()
            self._worker_thread = threading.Thread(
                target=self._run_reconnect_loop,
                name="broker-ws-mux",
                daemon=True,
            )
            self._worker_thread.start()

    def _run_reconnect_loop(self) -> None:
        import websocket  # pip install websocket-client

        while not self._stop_event.is_set():
            with self._lock:
                desired_symbols = set(self._ref_counts.keys())

            if not desired_symbols:
                self._wakeup_event.wait(timeout=1.0)
                self._wakeup_event.clear()
                continue

            headers = ["Authorization: Bearer " + self.auth_token] if self.auth_token else []
            loop_error: Optional[str] = None

            def on_open(ws: Any) -> None:
                with self._lock:
                    self._ws = ws
                    self._connected = True
                    self._reconnect_attempts = 0
                    self._last_error = None
                    self._sent_symbols.clear()
                    self._pending_dirty = True
                    self._flush_due_ts = 0.0
                self._flush_subscriptions()

            def on_message(ws: Any, message: str) -> None:
                _ = ws
                tick = self.parse_msg(message)
                if tick is None:
                    return
                buf = self.manager.get(tick.symbol)
                if buf is None:
                    return
                now = tick.ts or time.time()
                buf.add_quote_trade(
                    ltp=tick.ltp,
                    qty=tick.qty,
                    bid=tick.bid,
                    ask=tick.ask,
                    ts=now,
                )
                with self._lock:
                    self._last_msg_ts = now

            def on_error(ws: Any, error: Any) -> None:
                _ = ws
                nonlocal loop_error
                loop_error = f"WS error: {error}"

            def on_close(ws: Any, code: Any, reason: Any) -> None:
                _ = ws
                with self._lock:
                    self._ws = None
                    self._connected = False
                if not self._stop_event.is_set():
                    nonlocal loop_error
                    loop_error = loop_error or f"WS closed ({code}): {reason}"

            ws_app = websocket.WebSocketApp(
                self.url,
                header=headers,
                on_open=on_open,
                on_message=on_message,
                on_error=on_error,
                on_close=on_close,
            )

            try:
                ws_app.run_forever(
                    ping_interval=self.ping_interval,
                    ping_timeout=self.ping_timeout,
                )
            except Exception as exc:
                loop_error = str(exc)
            finally:
                with self._lock:
                    self._ws = None
                    self._connected = False

            if self._stop_event.is_set():
                break

            with self._lock:
                self._reconnect_attempts += 1
                self._last_error = loop_error or "Disconnected"
                attempt = self._reconnect_attempts
                has_subs = bool(self._ref_counts)

            if not has_subs:
                continue

            delay = min(self.base_backoff * (2 ** (attempt - 1)), self.max_backoff)
            jitter = random.uniform(0.0, min(1.0, delay * 0.25))
            self._stop_event.wait(timeout=delay + jitter)

    def subscribe_symbol(self, symbol: str) -> TradeTapeBuffer:
        """Register passive buffer and queue a debounced WS subscribe."""
        key = symbol.strip().upper()
        with self._lock:
            self._ref_counts[key] = self._ref_counts.get(key, 0) + 1
            self._schedule_flush_locked()

        buf = self.manager.subscribe(symbol=key, poll_fn=lambda _buf: None, interval=0.0)
        self._ensure_worker_started()
        self._wakeup_event.set()
        return buf

    def unsubscribe_symbol(self, symbol: str) -> None:
        """Decrement ref count; queue debounced WS unsubscribe at 0."""
        key = symbol.strip().upper()
        should_cleanup = False

        with self._lock:
            count = self._ref_counts.get(key, 0)
            if count <= 1:
                self._ref_counts.pop(key, None)
                should_cleanup = True
            else:
                self._ref_counts[key] = count - 1
            self._schedule_flush_locked()

        if should_cleanup:
            self.manager.unsubscribe(key)

    def status(self) -> Dict[str, Any]:
        now = time.time()
        with self._lock:
            age = None if self._last_msg_ts is None else max(0.0, now - self._last_msg_ts)
            return {
                "connected": self._connected,
                "subscribed_symbols": sorted(self._ref_counts.keys()),
                "sent_symbols": sorted(self._sent_symbols),
                "pending_flush": self._pending_dirty,
                "reconnect_attempts": self._reconnect_attempts,
                "last_error": self._last_error,
                "socket_age_seconds": age,
            }

    def close(self) -> None:
        """Flush final unsubscribe, cancel debounce timer, close socket."""
        self._stop_event.set()
        self._wakeup_event.set()

        with self._lock:
            timer = self._flush_timer
            self._flush_timer = None
            to_unsub = sorted(self._sent_symbols)
            self._ref_counts.clear()
            self._sent_symbols.clear()
            self._pending_dirty = False
            ws = self._ws
            self._ws = None
            self._connected = False
            worker = self._worker_thread

        if timer is not None:
            timer.cancel()

        if ws is not None and to_unsub:
            try:
                ws.send(json.dumps({"action": "unsubscribe", "symbols": to_unsub}))
            except Exception:
                pass
            try:
                ws.close()
            except Exception:
                pass

        if worker is not None and worker.is_alive():
            worker.join(timeout=3.0)

        self.manager.shutdown()
