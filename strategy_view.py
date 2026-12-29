import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from core.config import STOCKS
from core.data_fetcher import fetch_chart_timeframe_df
from core.ml_predictor import forecast_next_day_rf_details
from core.strategy_assistant import ask_strategy_assistant, build_strategy_plan
from core.technicals import calculate_macd, calculate_rsi
from ui.charts import PLOTLY_TV_CONFIG,open_stock_chart


def render_strategy_page(
    result_df: pd.DataFrame,
    stock_frames: dict[str, pd.DataFrame],
    data_source: str,
    internet_available: bool,
):
    st.title("🧭 Trading Strategy & AI Assistant")
    st.caption("Rule-based technical analysis + Random Forest context + optional LLM explanations")

    s_col, style_col, cap_col = st.columns([2, 1.4, 1.4])
    with s_col:
        strategy_stock = st.selectbox("Stock", STOCKS, key="strategy_stock_select")
    with style_col:
        strategy_style = st.selectbox(
            "Trading style",
            ["Intraday", "Swing Trading", "Long-term"],
            index=1,
            key="strategy_style_select",
        )
    with cap_col:
        strategy_capital = st.number_input(
            "Available capital (₹)",
            min_value=0.0,
            value=100000.0,
            step=5000.0,
            key="strategy_capital_input",
        )

    risk_pct = st.slider(
        "Risk budget per scenario (%)",
        min_value=0.25,
        max_value=2.0,
        value=0.75,
        step=0.25,
        key="strategy_risk_pct",
    )

    base_daily_df = stock_frames.get(strategy_stock, pd.DataFrame()) if isinstance(stock_frames, dict) else pd.DataFrame()

    if strategy_style == "Intraday":
        strategy_tf = st.selectbox(
            "Intraday candle timeframe",
            ["15m", "1h", "4h"],
            index=0,
            key="strategy_intraday_tf",
        )
        strategy_df = fetch_chart_timeframe_df(
            strategy_stock,
            strategy_tf,
            online_status=internet_available,
        )
        if strategy_df is None or strategy_df.empty:
            st.warning(
                "Intraday candles are unavailable. Falling back to daily history; "
                "do not treat this as an intraday signal."
            )
            strategy_df = base_daily_df
    else:
        strategy_tf = "Daily"
        strategy_df = base_daily_df

    plan = build_strategy_plan(strategy_df, strategy_style, strategy_capital, risk_pct)

    scan_row = (
        result_df[result_df["Stock"] == strategy_stock]
        if (result_df is not None and not result_df.empty and "Stock" in result_df.columns)
        else pd.DataFrame()
    )
    scan_px = float(scan_row.iloc[0]["Price"]) if (not scan_row.empty and pd.notna(scan_row.iloc[0].get("Price"))) else None

    rf_out = forecast_next_day_rf_details(
        base_daily_df,
        symbol=strategy_stock,
        current_price=scan_px,
        cache_epoch=st.session_state.get("rf_cache_epoch", 0),
    )
    rf_price = rf_out["forecast_price"] if pd.notna(rf_out["forecast_price"]) else None
    rf_return = round(rf_out["pred_ret"] * 100.0, 2) if pd.notna(rf_out["pred_ret"]) else None
    rf_mae = rf_out["cv_mae_pct"]

    if plan.get("ready"):
        st.subheader(f"{strategy_stock.replace('.NS', '')} · {strategy_style}")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Technical bias", plan["bias"])
        k2.metric("Current price", f"₹{plan['price']:,.2f}")
        k3.metric("RSI (14)", f"{plan['rsi']:.1f}")
        k4.metric("ATR (14)", f"₹{plan['atr']:.2f}")

        st.markdown("#### Strategy scenario (not an order)")
        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Illustrative entry zone", f"₹{plan['entry_low']:,.2f} – ₹{plan['entry_high']:,.2f}")
        p2.metric("ATR-based stop reference", f"₹{plan['stop']:,.2f}")
        p3.metric("ATR-based target reference", f"₹{plan['target']:,.2f}")
        p4.metric("Risk-limited quantity", f"{plan['quantity']:,} shares")

        r1, r2, r3 = st.columns(3)
        r1.metric("Risk budget", f"₹{plan['risk_budget']:,.2f}", f"{plan['risk_pct']:.2f}% of capital")
        r2.metric("Risk per share", f"₹{plan['risk_per_share']:,.2f}")
        r3.metric(
            "Potential reward / risk",
            f"{(plan['target'] - plan['price']) / max(plan['price'] - plan['stop'], 0.01):.2f}R",
        )

        if rf_price is not None:
            st.markdown("#### Random Forest context")
            f1, f2, f3 = st.columns(3)
            f1.metric("Next-day estimate", f"₹{rf_price:,.2f}", f"{rf_return:+.2f}%" if rf_return is not None else None)
            f2.metric("Cross-validation MAE", f"{float(rf_mae):.2f}%" if pd.notna(rf_mae) else "N/A")
            f3.metric("Scanner signal", str(scan_row.iloc[0]["Signal"]) if not scan_row.empty else "N/A")

        with st.expander("Why this scenario was produced", expanded=True):
            for reason in plan["reasons"]:
                st.write("• " + reason)
        for warning in plan["warnings"]:
            st.warning(warning)
    else:
        st.warning(plan.get("message", "Unable to build strategy from current data."))

    if (
        strategy_df is not None
        and not strategy_df.empty
        and {"Open", "High", "Low", "Close"}.issubset(strategy_df.columns)
    ):
        chart_data = strategy_df.copy().dropna(subset=["Open", "High", "Low", "Close"]).tail(180)
        for col in ("Open", "High", "Low", "Close"):
            chart_data[col] = chart_data[col].astype(float)

        if len(chart_data) >= 5:
            chart_data["EMA20"] = chart_data["Close"].ewm(span=20, adjust=False).mean()
            chart_data["EMA50"] = chart_data["Close"].ewm(span=50, adjust=False).mean()
            chart_data["EMA200"] = chart_data["Close"].ewm(span=200, adjust=False).mean()
            chart_data["RSI14"] = calculate_rsi(chart_data, 14)
            chart_macd, chart_signal = calculate_macd(chart_data)
            chart_data["MACD"] = chart_macd
            chart_data["MACD Signal"] = chart_signal
            chart_data["MACD Histogram"] = chart_macd - chart_signal

            st.markdown("---")
            st.subheader("📊 Interactive Technical Dashboard")
            chart_fig = make_subplots(
                rows=4,
                cols=1,
                shared_xaxes=True,
                vertical_spacing=0.035,
                row_heights=[0.52, 0.16, 0.16, 0.16],
                subplot_titles=("Price Action · EMA · Strategy Levels", "Volume", "RSI (14)", "MACD (12, 26, 9)"),
            )
            chart_fig.add_trace(
                go.Candlestick(
                    x=chart_data.index,
                    open=chart_data["Open"],
                    high=chart_data["High"],
                    low=chart_data["Low"],
                    close=chart_data["Close"],
                    name="Candles",
                    increasing_line_color="#089981",
                    decreasing_line_color="#f23645",
                ),
                row=1,
                col=1,
            )
            for ema_col, ema_color in [("EMA20", "#2563eb"), ("EMA50", "#f59e0b"), ("EMA200", "#7c3aed")]:
                chart_fig.add_trace(
                    go.Scatter(
                        x=chart_data.index,
                        y=chart_data[ema_col],
                        name=ema_col,
                        mode="lines",
                        line=dict(width=1.4, color=ema_color),
                    ),
                    row=1,
                    col=1,
                )
            if plan.get("ready"):
                for level_name, level_value, level_color in [
                    ("Entry low", plan.get("entry_low"), "#f59e0b"),
                    ("Entry high", plan.get("entry_high"), "#f59e0b"),
                    ("Stop", plan.get("stop"), "#ef4444"),
                    ("Target", plan.get("target"), "#10b981"),
                ]:
                    if level_value is not None and np.isfinite(float(level_value)):
                        chart_fig.add_hline(
                            y=float(level_value),
                            line_dash="dot",
                            line_width=1.3,
                            line_color=level_color,
                            annotation_text=level_name,
                            annotation_position="right",
                            row=1,
                            col=1,
                        )
            if "Volume" in chart_data.columns:
                vol_s = chart_data["Volume"].astype(float)
                vol_colors = [
                    "#089981" if c >= o else "#f23645"
                    for c, o in zip(chart_data["Close"], chart_data["Open"])
                ]
                chart_fig.add_trace(
                    go.Bar(x=chart_data.index, y=vol_s, name="Volume", marker_color=vol_colors, showlegend=False),
                    row=2,
                    col=1,
                )
            chart_fig.add_trace(
                go.Scatter(x=chart_data.index, y=chart_data["RSI14"], name="RSI 14", line=dict(color="#7c3aed", width=1.5)),
                row=3,
                col=1,
            )
            chart_fig.add_hline(y=70, line_dash="dash", line_color="#ef4444", row=3, col=1)
            chart_fig.add_hline(y=30, line_dash="dash", line_color="#10b981", row=3, col=1)
            chart_fig.add_trace(
                go.Scatter(x=chart_data.index, y=chart_data["MACD"], name="MACD", line=dict(color="#2563eb", width=1.4)),
                row=4,
                col=1,
            )
            chart_fig.add_trace(
                go.Scatter(
                    x=chart_data.index,
                    y=chart_data["MACD Signal"],
                    name="Signal",
                    line=dict(color="#f97316", width=1.2),
                ),
                row=4,
                col=1,
            )
            chart_fig.add_trace(
                go.Bar(
                    x=chart_data.index,
                    y=chart_data["MACD Histogram"],
                    name="Histogram",
                    marker_color="#94a3b8",
                    opacity=0.55,
                ),
                row=4,
                col=1,
            )

            chart_fig.update_layout(
                height=860,
                template="plotly_white",
                xaxis_rangeslider_visible=False,
                hovermode="x unified",
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
                margin=dict(l=20, r=25, t=75, b=20),
            )
            chart_fig.update_yaxes(title_text="₹", row=1, col=1)
            chart_fig.update_yaxes(title_text="Volume", row=2, col=1)
            chart_fig.update_yaxes(title_text="RSI", range=[0, 100], row=3, col=1)
            chart_fig.update_yaxes(title_text="MACD", row=4, col=1)
            st.plotly_chart(chart_fig, use_container_width=True, config=PLOTLY_TV_CONFIG)

    st.markdown("---")
    st.subheader("💬 Ask the AI Strategy Assistant")
    quick_prompts = [
        "What is the market today?",
        "Why is the current bias mixed?",
        "Explain RSI, EMA, MACD and volume",
        "How is risk and quantity calculated?",
        "What is the Random Forest forecast?",
    ]
    q_cols = st.columns(len(quick_prompts))
    clicked_prompt = None
    for idx, q_text in enumerate(quick_prompts):
        if q_cols[idx].button(q_text, key=f"quick_prompt_{idx}", use_container_width=True):
            clicked_prompt = q_text

    if "strategy_chat_history" not in st.session_state:
        st.session_state.strategy_chat_history = []
    for chat_item in st.session_state.strategy_chat_history[-8:]:
        with st.chat_message(chat_item["role"]):
            st.markdown(chat_item["content"])

    typed_question = st.chat_input("Example: Why is the current bias mixed?", key="strategy_chat_input")
    user_question = clicked_prompt or typed_question

    if user_question:
        market_snapshot = {"universe": "NIFTY 50", "feed_status": data_source}
        if result_df is not None and not result_df.empty and "Change %" in result_df.columns:
            market_snapshot.update(
                {
                    "stocks_with_data": int(len(result_df)),
                    "advancers": int((result_df["Change %"] > 0).sum()),
                    "decliners": int((result_df["Change %"] < 0).sum()),
                    "unchanged": int((result_df["Change %"] == 0).sum()),
                    "average_change_pct": round(float(result_df["Change %"].mean()), 2),
                    "top_gainers": result_df.nlargest(3, "Change %")[["Stock", "Change %"]].to_dict("records"),
                    "top_losers": result_df.nsmallest(3, "Change %")[["Stock", "Change %"]].to_dict("records"),
                }
            )
        selected_data_quality = (
            str(scan_row.iloc[0].get("Data Quality", "Unknown"))
            if not scan_row.empty
            else str(strategy_df.attrs.get("data_source", "Unknown") if strategy_df is not None else "Unknown")
        )
        context = {
            "stock": strategy_stock,
            "style": strategy_style,
            "capital": strategy_capital,
            "risk_pct": risk_pct,
            "bias": plan.get("bias", "Unavailable"),
            "current_price": plan.get("price"),
            "entry_zone": [plan.get("entry_low"), plan.get("entry_high")],
            "stop_reference": plan.get("stop"),
            "target_reference": plan.get("target"),
            "quantity": plan.get("quantity"),
            "reasons": plan.get("reasons", []),
            "random_forest_next_day_estimate": rf_price,
            "random_forest_return_pct": rf_return,
            "random_forest_cross_validation_mae_pct": rf_mae,
            "data_quality": selected_data_quality,
            "selected_timeframe": strategy_tf,
            "internet_available": bool(internet_available),
            "nifty50_market_snapshot": market_snapshot,
        }
        previous_history = st.session_state.strategy_chat_history[-10:]
        st.session_state.strategy_chat_history.append({"role": "user", "content": user_question})
        answer, _ = ask_strategy_assistant(user_question, context, conversation_history=previous_history)
        st.session_state.strategy_chat_history.append({"role": "assistant", "content": answer})
        st.rerun()

    if st.button("Clear assistant chat", key="clear_strategy_chat"):
        st.session_state.strategy_chat_history = []
        st.rerun()

    if st.button(f"open {strategy_stock.replace('.NS', '' )} Full Chart", key="strategy_open_chart_btn"):
        open_stock_chart(strategy_stock)
