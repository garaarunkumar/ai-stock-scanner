from datetime import datetime
import io
import json
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

from core.config import ALERTS_FILE, DEFAULT_PORTFOLIO, IST, PORTFOLIO_FILE


def _atomic_write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_path.replace(path)


def load_portfolio_state() -> tuple[list[dict], float, list[dict]]:
    """Loads saved portfolio holdings, realized P&L, and trade history from JSON."""
    if PORTFOLIO_FILE.exists():
        try:
            payload = json.loads(PORTFOLIO_FILE.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                saved_pf = payload.get("portfolio")
                saved_pnl = float(payload.get("realized_pnl", 0.0))
                saved_trades = payload.get("trade_history", [])
                if isinstance(saved_pf, list):
                    return (
                        saved_pf,
                        saved_pnl,
                        saved_trades if isinstance(saved_trades, list) else [],
                    )
        except Exception:
            pass
    return [dict(item) for item in DEFAULT_PORTFOLIO], 0.0, []


def save_portfolio_state() -> None:
    """Persists current portfolio holdings, realized P&L, and trade log to JSON."""
    payload = {
        "portfolio": st.session_state.portfolio,
        "realized_pnl": float(st.session_state.realized_pnl),
        "trade_history": st.session_state.trade_history,
    }
    _atomic_write_json(PORTFOLIO_FILE, payload)


def load_alerts_state() -> list[dict]:
    """Loads saved watchlist alerts from JSON."""
    if ALERTS_FILE.exists():
        try:
            payload = json.loads(ALERTS_FILE.read_text(encoding="utf-8"))
            if isinstance(payload, list):
                return payload
        except Exception:
            pass
    return []


def save_alerts_state(alerts: list[dict]) -> None:
    """Persists watchlist alerts to JSON."""
    _atomic_write_json(ALERTS_FILE, alerts)


def init_session_state(default_stock: str) -> None:
    if (
        "portfolio" not in st.session_state
        or "realized_pnl" not in st.session_state
        or "trade_history" not in st.session_state
    ):
        loaded_pf, loaded_pnl, loaded_trades = load_portfolio_state()
        st.session_state.portfolio = loaded_pf
        st.session_state.realized_pnl = loaded_pnl
        st.session_state.trade_history = loaded_trades

    if "alerts" not in st.session_state:
        st.session_state.alerts = load_alerts_state()
    if "triggered_alert_ids" not in st.session_state:
        st.session_state.triggered_alert_ids = []
    if "rf_cache_epoch" not in st.session_state:
        st.session_state.rf_cache_epoch = 0
    if "selected_analysis_stock" not in st.session_state:
        st.session_state.selected_analysis_stock = default_stock
    if "_pending_analysis_stock" not in st.session_state:
        st.session_state._pending_analysis_stock = None
    if "selected_symbol" not in st.session_state:
        st.session_state.selected_symbol = default_stock


    if st.session_state._pending_analysis_stock is not None:
        target_stock = st.session_state._pending_analysis_stock
        st.session_state.selected_analysis_stock = target_stock
        st.session_state.selected_symbol = target_stock
        if "analysis_stock_select" in st.session_state:
            st.session_state["analysis_stock_select"] = target_stock
        if "nav_page_radio" in st.session_state:
            st.session_state["nav_page_radio"] = "Analysis"
        st.session_state._pending_analysis_stock = None


def _record_trade_event(
    side: str, symbol: str, qty: int, price: float, pnl: Optional[float] = None
) -> None:
    st.session_state.trade_history.insert(
        0,
        {
            "Time (IST)": datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S"),
            "Side": side,
            "Stock": symbol,
            "Shares": int(qty),
            "Price (₹)": round(float(price), 2),
            "Realized P&L (₹)": round(float(pnl), 2) if pnl is not None else None,
        },
    )


def buy_holding(symbol: str, qty: int, buy_px: float) -> None:
    if qty <= 0 or buy_px <= 0:
        st.warning("Shares and price must be greater than zero.")
        return
    for item in st.session_state.portfolio:
        if item["Stock"] == symbol:
            old_shares = int(item["Shares"])
            old_px = float(item["Buy Price"])
            new_shares = old_shares + int(qty)
            item["Shares"] = new_shares
            item["Buy Price"] = round(
                ((old_shares * old_px) + (int(qty) * float(buy_px))) / new_shares, 2
            )
            _record_trade_event("BUY", symbol, qty, buy_px)
            save_portfolio_state()
            return
    st.session_state.portfolio.append(
        {"Stock": symbol, "Shares": int(qty), "Buy Price": round(float(buy_px), 2)}
    )
    _record_trade_event("BUY", symbol, qty, buy_px)
    save_portfolio_state()


def sell_holding(symbol: str, qty: int, sell_px: float) -> bool:
    if qty <= 0 or sell_px <= 0:
        st.warning("Sell shares and price must be greater than zero.")
        return False
    for idx, item in enumerate(st.session_state.portfolio):
        if item["Stock"] == symbol:
            held = int(item["Shares"])
            if qty > held:
                st.error(f"Cannot sell {qty} shares of {symbol} (you hold {held}).")
                return False
            trade_pnl = (float(sell_px) - float(item["Buy Price"])) * int(qty)
            st.session_state.realized_pnl = round(
                float(st.session_state.realized_pnl) + trade_pnl, 2
            )
            remaining = held - int(qty)
            if remaining == 0:
                st.session_state.portfolio.pop(idx)
            else:
                item["Shares"] = remaining
            _record_trade_event("SELL", symbol, qty, sell_px, pnl=trade_pnl)
            save_portfolio_state()
            return True
    st.error(f"You do not hold {symbol} in your portfolio to sell.")
    return False


def evaluate_alerts(df: pd.DataFrame, alerts: list[dict]) -> list[dict]:
    if df is None or df.empty or not alerts:
        return []

    lookup = {str(r["Stock"]): r for _, r in df.iterrows()}
    triggered = []

    for alert in alerts:
        if not alert.get("enabled", True):
            continue
        sym = alert.get("stock")
        row = lookup.get(sym)
        if row is None:
            continue

        metric = alert.get("metric")
        op = alert.get("operator")
        threshold = float(alert.get("threshold", 0.0))
        actual = float(row.get(metric, 0.0))

        matched = (op == ">=" and actual >= threshold) or (op == "<=" and actual <= threshold)
        if matched:
            triggered.append(
                {
                    "id": alert["id"],
                    "stock": sym,
                    "metric": metric,
                    "operator": op,
                    "threshold": threshold,
                    "actual": round(actual, 2),
                    "message": f"{sym.replace('.NS', '')} {metric} is {actual:.2f} ({op} {threshold:.2f})",
                }
            )
    return triggered


@st.cache_data(ttl=120, show_spinner=False)
def build_excel_report_bytes(
    scanner_csv: str,
    portfolio_json: str,
    trade_json: str,
) -> Optional[bytes]:
    """Cached multi-sheet .xlsx builder so page rerenders don't rebuild Excel files."""
    engine = None
    for candidate in ("openpyxl", "xlsxwriter"):
        try:
            __import__(candidate)
            engine = candidate
            break
        except ImportError:
            continue

    if engine is None:
        return None

    scanner_df = pd.read_csv(io.StringIO(scanner_csv)) if scanner_csv else pd.DataFrame()
    portfolio_items = json.loads(portfolio_json) if portfolio_json else []
    trade_log = json.loads(trade_json) if trade_json else []

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine=engine) as writer:
        if not scanner_df.empty:
            scanner_df.to_excel(writer, sheet_name="Scanner", index=False)
        pf_export_df = (
            pd.DataFrame(portfolio_items)
            if portfolio_items
            else pd.DataFrame(columns=["Stock", "Shares", "Buy Price"])
        )
        pf_export_df.to_excel(writer, sheet_name="Portfolio", index=False)
        tr_export_df = (
            pd.DataFrame(trade_log)
            if trade_log
            else pd.DataFrame(
                columns=["Time (IST)", "Side", "Stock", "Shares", "Price (₹)", "Realized P&L (₹)"]
            )
        )
        tr_export_df.to_excel(writer, sheet_name="Trade History", index=False)
    buf.seek(0)
    return buf.getvalue()