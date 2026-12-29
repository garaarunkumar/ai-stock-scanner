from datetime import datetime

import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

from core.config import IST, STOCKS
from ui.charts import open_stock_chart,render_clickable_stock_table
from core.persistence import buy_holding, save_alerts_state, sell_holding


def render_observation_page(result_df: pd.DataFrame):
    st.header("👀 Observation Center")
    if result_df is None or result_df.empty or "Score" not in result_df.columns:
        st.warning("Live/cached scores unavailable right now. Connect once to populate market data.")
        return

    valid_df = result_df.dropna(subset=["Score"]).copy()
    if valid_df.empty:
        st.warning("Live/cached scores unavailable right now. Connect once to populate market data.")
        return

    buy_df = valid_df.sort_values("Score", ascending=False).head(5)
    sell_df = valid_df.sort_values("Score", ascending=True).head(5)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("🟢 Most Wanted (Highest Score)")
        render_clickable_stock_table(
            buy_df[["Stock", "Price", "Change %", "Rel Vol", "RSI", "Score"]],
            key="obs_wanted_tbl",
        )
    with col2:
        st.subheader("🔴 Most Sold (Lowest Score)")
        render_clickable_stock_table(
            sell_df[["Stock", "Price", "Change %", "Rel Vol", "RSI", "Score"]],
            key="obs_sold_tbl",
        )

    fig = px.bar_polar(
        buy_df,
        r="Score",
        theta="Stock",
        color="Score",
        color_continuous_scale="Tealgrn",
        title="AI Strength Score Comparison",
        template="plotly_white",
    )
    st.plotly_chart(fig, use_container_width=True)


def render_radar_page(result_df: pd.DataFrame):
    st.header("📡 AI Radar (High-Conviction Buy Signals)")
    if result_df is None or result_df.empty:
        st.warning("No market scan data available right now.")
        return

    min_radar_rel_vol = st.number_input(
        "Minimum Relative Volume (x)",
        min_value=0.0,
        max_value=10.0,
        value=0.0,
        step=0.25,
        key="radar_rel_vol",
    )
    buy_signals = result_df[(result_df["Score"] >= 70) & (result_df["Rel Vol"] >= min_radar_rel_vol)]
    if buy_signals.empty:
        st.warning("No stocks currently meet the selected Score and Relative Volume filters.")
        return

    render_clickable_stock_table(
        buy_signals[["Stock", "Sector", "Price", "Change %", "Rel Vol", "Turnover (Cr)", "RSI", "Score"]],
        key="rader_signals_tbl",
    )
    st.markdown("#### 🎯 Quick Jump to Analysis")
    r1, r2 = st.columns([3, 1])
    radar_jump_stock = r1.selectbox(
        "Pick a radar signal to inspect",
        options=buy_signals["Stock"].tolist(),
        key="radar_jump_stock",
        label_visibility="collapsed",
    )
    if r2.button("📊 View in Analysis", use_container_width=True, key="radar_jump_btn"):
        st.session_state._pending_analysis_stock = radar_jump_stock
        st.rerun()


def render_alerts_page(triggered_alerts: list[dict]):
    st.header("🔔 Price & Indicator Alert Watchlist (Persistent via alerts_data.json)")

    with st.form("create_alert_form", clear_on_submit=True):
        a1, a2, a3, a4, a5 = st.columns([2.0, 1.5, 1.1, 1.4, 1.5])
        al_stock = a1.selectbox("Stock", STOCKS, key="al_stock_sel")
        al_metric = a2.selectbox("Metric", ["Price", "RSI", "Rel Vol"], key="al_metric_sel")
        al_op = a3.selectbox("Condition", [">=", "<="], key="al_op_sel")
        default_thresh = 1500.0 if al_metric == "Price" else (70.0 if al_metric == "RSI" else 1.5)
        al_thresh = float(a4.number_input("Value", value=default_thresh, step=0.25, key="al_val_input"))
        al_submit = a5.form_submit_button("➕ Add Alert", use_container_width=True)

        if al_submit:
            new_id = f"{al_stock}_{al_metric}_{al_op}_{al_thresh}_{int(datetime.now(IST).timestamp())}"
            st.session_state.alerts.append(
                {
                    "id": new_id,
                    "stock": al_stock,
                    "metric": al_metric,
                    "operator": al_op,
                    "threshold": al_thresh,
                    "enabled": True,
                }
            )
            save_alerts_state(st.session_state.alerts)
            st.rerun()

    if triggered_alerts:
        st.success(f"Triggered ({len(triggered_alerts)}): " + " | ".join(x["message"] for x in triggered_alerts))
        if st.button("🔊 Speak Triggered Alerts", key="speak_alerts_btn"):
            spoken = ". ".join(x["message"] for x in triggered_alerts).replace('"', "'")
            components.html(
                f"""<script>window.speechSynthesis.cancel(); window.speechSynthesis.speak(new SpeechSynthesisUtterance("{spoken}"));</script>""",
                height=0,
            )

    if not st.session_state.get("alerts"):
        st.info("No alerts configured yet. Add a Price, RSI, or Rel Vol rule above.")
    else:
        for idx, al in enumerate(list(st.session_state.alerts)):
            c1, c2, c3, c4 = st.columns([3.5, 1, 1, 1])
            c1.markdown(
                f"**{al['stock']}** — `{al['metric']} {al['operator']} {al['threshold']}` "
                f"({'Active' if al.get('enabled', True) else 'Paused'})"
            )
            if c2.button(" Chart", key=f"al_chart_{idx}", use_container_width=True):
                open_stock_chart(al["stock"])
            toggle_lbl = "Pause" if al.get("enabled", True) else "Enable"
            if c3.button(toggle_lbl, key=f"al_tog_{idx}", use_container_width=True):
                st.session_state.alerts[idx]["enabled"] = not al.get("enabled", True)
                save_alerts_state(st.session_state.alerts)
                st.rerun()
            if c4.button("Delete", key=f"al_del_{idx}", use_container_width=True):
                st.session_state.alerts.pop(idx)
                save_alerts_state(st.session_state.alerts)
                st.rerun()


def render_portfolio_page(result_df: pd.DataFrame):
    st.header("💼 Portfolio Tracker (Persistent via portfolio_data.json)")
    price_lookup = (
        dict(zip(result_df["Stock"], result_df["Price"]))
        if (result_df is not None and not result_df.empty and {"Stock", "Price"}.issubset(result_df.columns))
        else {}
    )

    with st.form("trade_holding_form", clear_on_submit=True):
        col1, col2, col3, col4, col5 = st.columns([1.4, 2.0, 1.3, 1.6, 1.7])
        side = col1.selectbox("Side", ["BUY", "SELL"])
        new_stock = col2.selectbox("Stock", STOCKS)
        new_shares = int(col3.number_input("Shares", min_value=1, value=1, step=1))
        default_px = float(price_lookup.get(new_stock, 1000.0))
        new_px = float(col4.number_input("Price (₹)", min_value=0.01, value=default_px, step=0.5))
        submitted = col5.form_submit_button("Execute Trade", use_container_width=True)
        if submitted:
            if side == "BUY":
                buy_holding(new_stock, new_shares, new_px)
                st.rerun()
            elif sell_holding(new_stock, new_shares, new_px):
                st.rerun()

    active_portfolio = [p for p in st.session_state.get("portfolio", []) if int(p["Shares"]) > 0]

    if active_portfolio:
        rows = []
        for item in active_portfolio:
            sym = item["Stock"]
            shares = int(item["Shares"])
            buy_px = float(item["Buy Price"])
            ltp = float(price_lookup.get(sym, buy_px))
            invested = shares * buy_px
            current_val = shares * ltp
            pnl = current_val - invested
            pnl_pct = (pnl / invested * 100) if invested else 0.0
            rows.append(
                {
                    "Stock": sym,
                    "Shares": shares,
                    "Buy Price": round(buy_px, 2),
                    "LTP": round(ltp, 2),
                    "Invested": round(invested, 2),
                    "Current Value": round(current_val, 2),
                    "P&L (₹)": round(pnl, 2),
                    "P&L (%)": round(pnl_pct, 2),
                }
            )

        pf_df = pd.DataFrame(rows)
        total_inv = pf_df["Invested"].sum()
        total_val = pf_df["Current Value"].sum()
        total_pnl = total_val - total_inv
        total_pnl_pct = (total_pnl / total_inv * 100) if total_inv else 0.0

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Invested", f"₹{total_inv:,.2f}")
        m2.metric("Current Value", f"₹{total_val:,.2f}")
        m3.metric("Unrealized P&L", f"₹{total_pnl:,.2f}", f"{total_pnl_pct:+.2f}%")
        m4.metric("Realized P&L", f"₹{st.session_state.get('realized_pnl', 0.0):,.2f}")

        render_clickable_stock_table(pf_df, key="pf_holdings_tbl")

        st.subheader("Buy / Sell Added Holdings")
        for item in list(active_portfolio):
            sym = item["Stock"]
            shares = int(item["Shares"])
            buy_px = float(item["Buy Price"])
            ltp = float(price_lookup.get(sym, buy_px))

            c1, c2, c3, c4, c5 = st.columns([2.5, 1.3, 1.5, 1.1, 1.1])
            c1.markdown(f"**{sym}** — {shares} sh | Avg: ₹{buy_px:,.2f} | LTP: ₹{ltp:,.2f}")
            adj_qty = int(
                c2.number_input(
                    "Qty",
                    min_value=1,
                    max_value=shares,
                    value=1,
                    step=1,
                    key=f"pf_qty_{sym}",
                    label_visibility="collapsed",
                )
            )
            adj_px = float(
                c3.number_input(
                    "Price",
                    min_value=0.01,
                    value=ltp,
                    step=0.5,
                    key=f"pf_px_{sym}",
                    label_visibility="collapsed",
                )
            )
            if c4.button("Buy", key=f"pf_buy_{sym}", use_container_width=True):
                buy_holding(sym, adj_qty, adj_px)
                st.rerun()
            if c5.button("Sell", key=f"pf_sell_{sym}", use_container_width=True):
                if sell_holding(sym, adj_qty, adj_px):
                    st.rerun()
    else:
        st.info("No holdings in your portfolio yet.")
        if st.session_state.get("realized_pnl", 0.0) != 0.0:
            st.metric("Realized P&L", f"₹{st.session_state['realized_pnl']:,.2f}")

    if st.session_state.get("trade_history"):
        st.markdown("---")
        st.subheader("📜 Executed Trade History")
        render_clickable_stock_table(pd.DataFrame(st.session_state["trade_history"]), key="pf_trade_history_tbl",)

    st.markdown("---")
    st.subheader("📥 Export Portfolio & Trades")
    stamp_ist = datetime.now(IST).strftime("%Y%m%d_%H%M")
    p_ex1, p_ex2 = st.columns(2)
    pf_csv_df = (
        pd.DataFrame(st.session_state["portfolio"])
        if st.session_state.get("portfolio")
        else pd.DataFrame(columns=["Stock", "Shares", "Buy Price"])
    )
    tr_csv_df = (
        pd.DataFrame(st.session_state["trade_history"])
        if st.session_state.get("trade_history")
        else pd.DataFrame(columns=["Time (IST)", "Side", "Stock", "Shares", "Price (₹)", "Realized P&L (₹)"])
    )
    p_ex1.download_button(
        label="📄 Download Holdings (CSV)",
        data=pf_csv_df.to_csv(index=False).encode("utf-8"),
        file_name=f"portfolio_holdings_{stamp_ist}.csv",
        mime="text/csv",
        use_container_width=True,
        key="dl_pf_csv",
    )
    p_ex2.download_button(
        label="📜 Download Trade History (CSV)",
        data=tr_csv_df.to_csv(index=False).encode("utf-8"),
        file_name=f"trade_history_{stamp_ist}.csv",
        mime="text/csv",
        use_container_width=True,
        key="dl_trades_csv",
    )
