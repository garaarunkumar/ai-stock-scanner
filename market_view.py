from datetime import datetime
import json

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from core.config import IST
from core.persistence import build_excel_report_bytes
from ui.charts import (
    PLOTLY_TV_CONFIG,
    open_stock_chart,
    render_breadth_and_movers,
    render_clickable_stock_table,
    render_sector_treemap,
)


def render_market_page(result_df: pd.DataFrame, stock_frames: dict[str, pd.DataFrame]):
    st.title("📈 Real-Time Market Explorer (NIFTY 50)")
    if result_df is None or result_df.empty:
        st.warning("No market data available right now. Click 'Refresh Market Data' in the sidebar.")
        return

    render_breadth_and_movers(result_df, top_n=5)
    st.markdown("---")

    sector_options = ["All Sectors"] + sorted(result_df["Sector"].dropna().unique().tolist())
    selected_sector = st.selectbox("Filter Sector", sector_options, key="mkt_sector_filter")
    sector_df = (
        result_df
        if selected_sector == "All Sectors"
        else result_df[result_df["Sector"] == selected_sector].copy()
    )

    render_sector_treemap(sector_df)

    st.markdown("---")
    st.subheader("⚡ Market Pulse Dashboard")
    pulse_left, pulse_right = st.columns([1.05, 1.65], gap="large")
    with pulse_left:
        sector_perf = (
            result_df.groupby("Sector", as_index=False)["Change %"].mean().sort_values("Change %", ascending=True)
        )
        sector_fig = go.Figure(
            go.Bar(
                x=sector_perf["Change %"],
                y=sector_perf["Sector"],
                orientation="h",
                marker=dict(
                    color=sector_perf["Change %"],
                    colorscale=[[0, "#ef4444"], [0.5, "#94a3b8"], [1, "#10b981"]],
                    cmid=0,
                    line=dict(width=0),
                ),
                hovertemplate="%{y}<br>Average change: %{x:.2f}%<extra></extra>",
            )
        )
        sector_fig.update_layout(
            height=390,
            template="plotly_white",
            title="Average sector move",
            xaxis_title="Average change (%)",
            yaxis_title="",
            margin=dict(l=8, r=12, t=48, b=25),
        )
        sector_fig.add_vline(x=0, line_dash="dot", line_color="#64748b", opacity=0.7)
        st.plotly_chart(sector_fig, use_container_width=True, config=PLOTLY_TV_CONFIG)

    with pulse_right:
        pulse_symbols = sector_df["Stock"].dropna().tolist()
        if pulse_symbols:
            pulse_symbol = st.selectbox("Chart stock", pulse_symbols, key="market_pulse_stock")
            pulse_frame = stock_frames.get(pulse_symbol, pd.DataFrame()) if isinstance(stock_frames, dict) else pd.DataFrame()
            if (
                pulse_frame is not None
                and not pulse_frame.empty
                and {"Open", "High", "Low", "Close"}.issubset(pulse_frame.columns)
            ):
                pulse_frame = pulse_frame.tail(90).copy()
                for col in ("Open", "High", "Low", "Close"):
                    pulse_frame[col] = pulse_frame[col].astype(float)
                pulse_frame["EMA20"] = pulse_frame["Close"].ewm(span=20, adjust=False).mean()
                pulse_fig = make_subplots(
                    rows=2,
                    cols=1,
                    shared_xaxes=True,
                    vertical_spacing=0.06,
                    row_heights=[0.74, 0.26],
                    subplot_titles=("Price action · EMA 20", "Volume"),
                )
                pulse_fig.add_trace(
                    go.Candlestick(
                        x=pulse_frame.index,
                        open=pulse_frame["Open"],
                        high=pulse_frame["High"],
                        low=pulse_frame["Low"],
                        close=pulse_frame["Close"],
                        name="Price",
                        increasing_line_color="#10b981",
                        decreasing_line_color="#ef4444",
                    ),
                    row=1,
                    col=1,
                )
                pulse_fig.add_trace(
                    go.Scatter(
                        x=pulse_frame.index,
                        y=pulse_frame["EMA20"],
                        name="EMA 20",
                        line=dict(color="#2563eb", width=1.6),
                    ),
                    row=1,
                    col=1,
                )
                if "Volume" in pulse_frame.columns:
                    vol_s = pulse_frame["Volume"].astype(float)
                    vcolors = [
                        "#10b981" if c >= o else "#ef4444"
                        for c, o in zip(pulse_frame["Close"], pulse_frame["Open"])
                    ]
                    pulse_fig.add_trace(
                        go.Bar(
                            x=pulse_frame.index,
                            y=vol_s,
                            name="Volume",
                            marker_color=vcolors,
                            showlegend=False,
                        ),
                        row=2,
                        col=1,
                    )
                pulse_fig.update_layout(
                    height=390,
                    template="plotly_white",
                    hovermode="x unified",
                    xaxis_rangeslider_visible=False,
                    margin=dict(l=8, r=12, t=48, b=20),
                )
                st.plotly_chart(pulse_fig, use_container_width=True, config=PLOTLY_TV_CONFIG)
                st.caption("Uses the app's selected feed/cache. Offline cached candles are not live market prices.")
            else:
                st.info("No OHLC candles available for this stock in the current feed.")
        else:
            st.info("No stocks available in the selected sector.")

    st.markdown("---")
    st.subheader(f"{selected_sector} Watchlist Quotes")
    cards = [row for _, row in sector_df.iterrows()]
    for i in range(0, len(cards), 5):
        row_cards = cards[i : i + 5]
        cols = st.columns(len(row_cards))
        for idx, row in enumerate(row_cards):
            sym = str(row["Stock"])
            cols[idx].metric(
                label=f"{row['Stock']} ({row['Signal']})",
                value=f"₹{float(row['Price']):,.2f}",
                delta=f"{float(row['Change %']):+.2f}%",
            )
            if cols[idx].button(
                f"{sym.replace('.NS', '')} chart",
                key=f"mkt_card_btn_{sym}",
                use_container_width=True,
            ):
                open_stock_chart(sym)

    st.subheader("Live Market Overview")
    f1, f2 = st.columns(2)
    min_score = f1.number_input("Min Technical Score", min_value=0, max_value=100, value=0, step=5, key="mkt_min_score")
    min_rel_vol = f2.number_input("Min Rel Vol (x)", min_value=0.0, max_value=20.0, value=0.0, step=0.25, key="mkt_min_rel_vol")

    score_filter = sector_df["Score"].isna() | (sector_df["Score"] >= min_score)
    view_df = sector_df[score_filter & (sector_df["Rel Vol"] >= min_rel_vol)].copy()

    display_cols = [
        "Stock",
        "Sector",
        "Price",
        "Change %",
        "Rel Vol",
        "Turnover (Cr)",
        "RSI",
        "Score",
        "Signal",
        "VWAP Regime",
        "VWAP Dist %",
        "VWAP Slope",
        "Data Quality",
    ]
    available_cols = [c for c in display_cols if c in view_df.columns]
    render_clickable_stock_table(
        view_df[available_cols],
        key="mkt_overview_tbl",
        column_config={
            "Price": st.column_config.NumberColumn("Price (₹)", format="₹%.2f"),
            "Change %": st.column_config.NumberColumn("Change %", format="%+.2f%%"),
            "Rel Vol": st.column_config.NumberColumn("Rel Vol", format="%.2fx"),
            "Turnover (Cr)": st.column_config.NumberColumn("Turnover (₹ Cr)", format="₹%.2f Cr"),
            "VWAP Dist %": st.column_config.NumberColumn("VWAP Dist (%)", format="%+.2f%%"),
            "VWAP Slope": st.column_config.NumberColumn("VWAP Slope", format="%+.4f"),
        },
    )

    if not view_df.empty:
        st.markdown("#### 🎯 Quick Jump to Analysis")
        j1, j2 = st.columns([3, 1])
        jump_stock = j1.selectbox(
            "Pick a stock from the filtered list",
            options=view_df["Stock"].tolist(),
            key="market_jump_stock",
            label_visibility="collapsed",
        )
        if j2.button("📊 View in Analysis", use_container_width=True, key="market_jump_btn"):
            st.session_state._pending_analysis_stock = jump_stock
            st.rerun()

    st.markdown("#### 📥 Export Scanner Data")
    stamp_ist = datetime.now(IST).strftime("%Y%m%d_%H%M")
    ex1, ex2 = st.columns(2)
    csv_data = view_df[available_cols].to_csv(index=False)
    ex1.download_button(
        label="📄 Download Filtered Scanner (CSV)",
        data=csv_data.encode("utf-8"),
        file_name=f"nifty50_scanner_{stamp_ist}.csv",
        mime="text/csv",
        use_container_width=True,
        key="dl_scanner_csv",
    )
    xlsx_bytes = build_excel_report_bytes(
        csv_data,
        json.dumps(st.session_state.get("portfolio", [])),
        json.dumps(st.session_state.get("trade_history", [])),
    )
    if xlsx_bytes is not None:
        ex2.download_button(
            label="📊 Download Full Report (Excel .xlsx)",
            data=xlsx_bytes,
            file_name=f"nifty50_report_{stamp_ist}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
            key="dl_full_xlsx",
        )
    else:
        ex2.caption("Install `openpyxl` for multi-sheet `.xlsx` export.")
