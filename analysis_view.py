import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from core.config import STOCKS
from views.advanced_ai_view import render_advanced_ai_panel
from core.data_fetcher import fetch_chart_timeframe_df
from core.ml_predictor import forecast_next_day_rf_details
from core.persistence import buy_holding, sell_holding
from core.technicals import (
    add_session_vwap,
    classify_session_regimes,
    detect_order_blocks_and_sl,
    fetch_fo_oi_snapshot,
    filter_nse_regular_session,
    run_signal_backtest,
    simulate_vwap_pullback_intrabar,
)
from ui.charts import (
    render_live_analysis_chart,
    render_position_size_calculator,
    render_vwap_backtest_panel,
    open_stock_footprint,
)


def render_analysis_page(
    result_df: pd.DataFrame,
    stock_frames: dict[str, pd.DataFrame],
    internet_available: bool,
):
    st.title("📊 Technical, Order Block, F&O OI & ML Analysis")
    preferred_stock = st.session_state.get("selected_analysis_stock", STOCKS[0])
    default_idx = STOCKS.index(preferred_stock) if preferred_stock in STOCKS else 0
    selected_stock = st.selectbox("Select Stock Symbol", STOCKS, index=default_idx, key="analysis_stock_select")
    st.session_state.selected_analysis_stock = selected_stock

    df = stock_frames.get(selected_stock, pd.DataFrame()) if isinstance(stock_frames, dict) else pd.DataFrame()
    matched_rows = (
        result_df[result_df["Stock"] == selected_stock]
        if (result_df is not None and not result_df.empty and "Stock" in result_df.columns)
        else pd.DataFrame()
    )

    if df is None or df.empty:
        st.warning(f"No historical OHLC data available for {selected_stock} right now.")
        return

    row = matched_rows.iloc[0] if not matched_rows.empty else None
    current_px = (
        float(row["Price"])
        if (row is not None and pd.notna(row.get("Price")))
        else float(df["Close"].astype(float).iloc[-1])
    )
    change_pct = float(row["Change %"]) if (row is not None and pd.notna(row.get("Change %"))) else 0.0
    rsi_display = f"{float(row['RSI']):.2f}" if (row is not None and pd.notna(row.get("RSI"))) else "N/A"
    score_val = row["Score"] if (row is not None and pd.notna(row.get("Score"))) else None
    signal_val = str(row["Signal"]) if (row is not None and pd.notna(row.get("Signal"))) else "N/A"

    bull_ob, bear_ob = detect_order_blocks_and_sl(df)
    ob_sl = bull_ob["sl"] if (bull_ob and current_px > bull_ob["sl"]) else None
    risk_per_share = round(current_px - ob_sl, 2) if ob_sl is not None else None
    target_2r = round(current_px + (2 * risk_per_share), 2) if risk_per_share is not None else None

    rf_out = forecast_next_day_rf_details(
        df,
        symbol=selected_stock,
        current_price=current_px,
        cache_epoch=st.session_state.get("rf_cache_epoch", 0),
    )
    pred_px = rf_out["forecast_price"]
    pred_pct = round(rf_out["pred_ret"] * 100.0, 2) if pd.notna(rf_out["pred_ret"]) else None
    mae_pct = rf_out["cv_mae_pct"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Current Price", f"₹{current_px:,.2f}", f"{change_pct:+.2f}%")
    if pd.notna(pred_px) and pred_pct is not None:
        mae_caption = f"MAE: ±{mae_pct:.2f}%" if mae_pct is not None else f"{pred_pct:+.2f}%"
        c2.metric("AI Next-Day Forecast", f"₹{float(pred_px):,.2f}", f"{pred_pct:+.2f}% ({mae_caption})")
    else:
        c2.metric("AI Next-Day Forecast", "N/A", "Insufficient history")
    c3.metric("RSI (14)", rsi_display)
    c4.metric("AI Strength Score", f"{score_val} / 100" if score_val is not None else "N/A", signal_val)

    hdr_left, hdr_fp, hdr_sell, hdr_buy = st.columns([4.2, 1.1, 1.3, 1.3])
    with hdr_left:
        chg_color = "#089981" if change_pct >= 0 else "#f23645"
        st.markdown(
            f"### {selected_stock.replace('.NS', '')} "
            f"<span style='font-size:16px;color:{chg_color};'>"
            f"₹{current_px:,.2f} ({change_pct:+.2f}%)</span>",
            unsafe_allow_html=True,
        )
    with hdr_fp:
        if st.button("🧩 Footprint", key=f"tv_fp_{selected_stock}", use_container_width=True):
            open_stock_footprint(selected_stock)
    with hdr_sell:
        sell_bid = round(max(current_px - 0.05, 0.05), 2)
        if st.button(f"SELL ₹{sell_bid:,.2f}", key=f"tv_sell_{selected_stock}", use_container_width=True):
            if sell_holding(selected_stock, 1, sell_bid):
                st.toast(f"Sold 1 {selected_stock} @ ₹{sell_bid:,.2f}")
    with hdr_buy:
        if st.button(f"BUY ₹{current_px:,.2f}", type="primary", key=f"tv_buy_{selected_stock}", use_container_width=True):
            buy_holding(selected_stock, 1, current_px)
            st.toast(f"Bought 1 {selected_stock} @ ₹{current_px:,.2f}")

    tf_col, oi_toggle_col, vwap_col, bands_col, sync_col = st.columns([1.8, 1.0, 0.9, 1.0, 1.1])
    with tf_col:
        selected_tf = st.radio(
            "Chart Timeframe",
            options=["15m", "1h", "4h", "1D"],
            index=3,
            horizontal=True,
            key="analysis_tf_radio",
        )
    with oi_toggle_col:
        show_oi_lines = st.toggle("Show OI Walls", value=True, key="analysis_show_oi_lines")
    with vwap_col:
        show_vwap = st.toggle("Show VWAP", value=True, key="analysis_show_vwap")
    with bands_col:
        show_vwap_bands = st.toggle("VWAP Bands", value=False, key="analysis_show_vwap_bands")
    with sync_col:
        live_chart_sync = st.toggle("30s Live Chart Fragment", value=True, key="analysis_live_frag")

    oi_data = fetch_fo_oi_snapshot(selected_stock, current_px)

    render_live_analysis_chart(
        selected_stock=selected_stock,
        timeframe=selected_tf,
        fallback_df=df,
        internet_available=internet_available,
        bull_ob=bull_ob,
        bear_ob=bear_ob,
        fallback_price=current_px,
        forecast_price=float(pred_px) if pd.notna(pred_px) else None,
        sl_price=ob_sl,
        target_price=target_2r,
        resistance_price=oi_data.get("resistance_strike") if show_oi_lines else None,
        support_price=oi_data.get("support_strike") if show_oi_lines else None,
        auto_refresh=live_chart_sync,
        show_vwap=show_vwap,
        show_vwap_bands=show_vwap_bands,
    )

    with st.expander("🤖 Advanced AI direction model", expanded=False):
        render_advanced_ai_panel(selected_stock, key_prefix="analysis")
    st.subheader("🛡️ Order Block & Stop-Loss Guidance")
    if ob_sl is not None and risk_per_share is not None and target_2r is not None:
        g1, g2, g3, g4 = st.columns(4)
        g1.metric("Bullish OB Zone", f"₹{bull_ob['low']} – ₹{bull_ob['high']}")
        g2.metric("Suggested Stop-Loss", f"₹{bull_ob['sl']}", f"-₹{risk_per_share}/sh")
        g3.metric("1:2 R:R Target", f"₹{target_2r}", f"+₹{round(2 * risk_per_share, 2)}/sh")
        g4.metric("Stop-Loss Distance", f"{round((risk_per_share / current_px) * 100, 2)}%")

        guidance_text = (
            f"{selected_stock.replace('.NS', '')} is trading at {current_px} rupees with a {signal_val} signal. "
            f"Nearest bullish order block is between {bull_ob['low']} and {bull_ob['high']} rupees. "
            f"Place stop loss below the order block at {bull_ob['sl']} rupees, risking {risk_per_share} rupees per share, "
            f"with a 1 to 2 reward target near {target_2r} rupees."
        )
    else:
        st.info("No active Bullish Order Block below current price in the last 40 candles.")
        ema20_last = round(float(df["Close"].astype(float).ewm(span=20, adjust=False).mean().iloc[-1]), 2)
        guidance_text = (
            f"{selected_stock.replace('.NS', '')} is trading at {current_px} rupees with RSI {rsi_display} "
            f"and a {signal_val} signal. No clean bullish order block is active below current price; "
            f"wait for a pullback or use a trailing stop below EMA 20 at {ema20_last} rupees."
        )

    st.caption(f"📋 **Trade Plan:** {guidance_text}")

    if st.button("🔊 Speak Order Block & Stop-Loss Guidance"):
        safe_speech = guidance_text.replace('"', "'")
        components.html(
            f"""
            <script>
                window.speechSynthesis.cancel();
                const msg = new SpeechSynthesisUtterance("{safe_speech}");
                msg.rate = 1.0;
                msg.pitch = 1.0;
                window.speechSynthesis.speak(msg);
            </script>
            """,
            height=0,
        )

    st.markdown("---")
    st.subheader("📌 F&O Open Interest & PCR Tracker")
    oi_chain = oi_data.get("chain_df", pd.DataFrame())
    pcr_val = oi_data.get("pcr")
    max_pain_val = oi_data.get("max_pain")
    res_strike = oi_data.get("resistance_strike")
    sup_strike = oi_data.get("support_strike")

    o1, o2, o3, o4 = st.columns(4)
    o1.metric("Put-Call Ratio (PCR)", f"{float(pcr_val):.2f}" if pcr_val is not None else "N/A", oi_data.get("sentiment", "Unavailable"))
    o2.metric("Max Pain", f"₹{float(max_pain_val):,.2f}" if max_pain_val is not None else "N/A")
    o3.metric(
        "Call OI Resistance",
        f"₹{float(res_strike):,.2f}" if res_strike is not None else "N/A",
        f"{int(oi_data.get('resistance_oi', 0)):,} OI",
    )
    o4.metric(
        "Put OI Support",
        f"₹{float(sup_strike):,.2f}" if sup_strike is not None else "N/A",
        f"{int(oi_data.get('support_oi', 0)):,} OI",
    )

    if oi_chain is not None and not oi_chain.empty:
        fig_oi = go.Figure()
        fig_oi.add_trace(
            go.Bar(
                x=oi_chain["Strike"].astype(str),
                y=oi_chain["CE OI"],
                name="Call OI (Resistance)",
                marker_color="#f23645",
            )
        )
        fig_oi.add_trace(
            go.Bar(
                x=oi_chain["Strike"].astype(str),
                y=oi_chain["PE OI"],
                name="Put OI (Support)",
                marker_color="#089981",
            )
        )
        fig_oi.update_layout(
            barmode="group",
            template="plotly_white",
            height=280,
            margin=dict(l=12, r=12, t=30, b=24),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        )
        st.plotly_chart(fig_oi, use_container_width=True)
    else:
        st.info("NSE Option Chain data is currently unavailable for this symbol.")

    st.caption(
        f"OI Feed: **{oi_data.get('source', 'Unavailable')}** • "
        f"Total Call OI: {int(oi_data.get('total_ce_oi', 0)):,} | "
        f"Total Put OI: {int(oi_data.get('total_pe_oi', 0)):,}"
    )

    st.markdown("---")
    render_position_size_calculator(selected_stock, current_px, suggested_sl=ob_sl)

    st.markdown("---")
    st.subheader("🧪 Historical Signal Backtester")
    bt1, bt2, bt3 = st.columns(3)
    bt_min_score = int(bt1.number_input("Entry Score Threshold", min_value=50, max_value=95, value=70, step=5, key="bt_score"))
    bt_sl_pct = float(bt2.number_input("Stop-Loss (%)", min_value=0.25, max_value=15.0, value=1.5, step=0.25, key="bt_sl"))
    bt_tgt_pct = float(bt3.number_input("Target (%)", min_value=0.5, max_value=30.0, value=3.0, step=0.5, key="bt_tgt"))

    bt_res = run_signal_backtest(df, min_score=bt_min_score, sl_pct=bt_sl_pct, target_pct=bt_tgt_pct)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Completed Trades", f"{bt_res['trades']}")
    m2.metric("Win Rate", f"{bt_res['win_rate_pct']:.1f}%")
    m3.metric("Cumulative Return", f"{bt_res['net_return_pct']:+.2f}%")
    m4.metric("Max Drawdown", f"{bt_res['max_drawdown_pct']:.2f}%")

    if not bt_res["log_df"].empty:
        st.dataframe(bt_res["log_df"], use_container_width=True, hide_index=True)
    else:
        st.info("No historical signals met this score threshold on the current chart window.")

    st.markdown("---")
    st.subheader("📐 VWAP Pullback Backtest (Intrabar)")
    if selected_tf in {"15m", "1h", "4h"}:
        intraday_raw = fetch_chart_timeframe_df(selected_stock, selected_tf, online_status=internet_available)
        if intraday_raw is not None and not intraday_raw.empty:
            sess_df = filter_nse_regular_session(intraday_raw)
            if not sess_df.empty:
                vwap_df = add_session_vwap(sess_df, bands=(1.0, 2.0))
                trades_df, vwap_summary = simulate_vwap_pullback_intrabar(vwap_df)
                regimes_df = classify_session_regimes(vwap_df)

                v1, v2, v3, v4 = st.columns(4)
                v1.metric("VWAP Trades", f"{vwap_summary['trades']}")
                v2.metric("Win Rate", f"{vwap_summary['win_rate_pct']:.2f}%")
                v3.metric("Expectancy", f"{vwap_summary['expectancy_pct']:+.3f}%")
                pf_display = f"{vwap_summary['profit_factor']:.2f}" if vwap_summary["profit_factor"] is not None else "N/A"
                v4.metric("Profit Factor", pf_display)

                render_vwap_backtest_panel(trades_df, regimes_df)
            else:
                st.info("No regular-session intraday bars found for this symbol.")
        else:
            st.info(f"No {selected_tf} intraday data available for {selected_stock}.")
    else:
        st.info("Switch **Chart Timeframe** to `15m`, `1h`, or `4h` to run the intraday VWAP pullback backtest.")
