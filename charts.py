from datetime import datetime
from typing import Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from core.config import IST, is_nse_market_open
from core.data_fetcher import fetch_chart_timeframe_df, get_nifty50_live_quotes
from core.persistence import buy_holding
from core.technicals import add_session_vwap, filter_nse_regular_session

PLOTLY_TV_CONFIG = {
    "displaylogo": False,
    "scrollZoom": True,
    "modeBarButtonsToAdd": ["drawline", "drawopenpath", "drawrect", "eraseshape"],
}


def _extract_ob_zone(ob):
    if not ob:
        return None
    if isinstance(ob, dict):
        low_val = ob.get("low", ob.get("bottom", ob.get("sl")))
        high_val = ob.get("high", ob.get("top", low_val))
        if low_val is not None and high_val is not None:
            return float(low_val), float(high_val)
        return None
    if isinstance(ob, (list, tuple)) and len(ob) >= 2:
        return float(ob[0]), float(ob[1])
    return None


def _format_vol_short(vol: float) -> str:
    if vol >= 1e7:
        return f"{vol / 1e6:.2f} M"
    if vol >= 1e5:
        return f"{vol / 1e5:.2f} L"
    if vol >= 1e3:
        return f"{vol / 1e3:.1f} K"
    return f"{vol:,.0f}"


def _candle_countdown_str(timeframe: str) -> str:
    now_ist = datetime.now(IST)
    if not is_nse_market_open(now_ist):
        return "Closed"
    tf_mins = {"15m": 15, "1h": 60, "4h": 240, "1D": 375}.get(timeframe, 375)
    mins_since_open = (now_ist.hour * 60 + now_ist.minute) - (9 * 60 + 15)
    rem_mins = tf_mins - (mins_since_open % tf_mins) - 1
    rem_secs = 59 - now_ist.second
    hrs, mins = divmod(max(rem_mins, 0), 60)
    return f"{hrs:02d}:{mins:02d}:{rem_secs:02d}"


def _add_vwap_traces(fig, df: pd.DataFrame, show_vwap: bool, show_vwap_bands: bool) -> None:
    if show_vwap and "VWAP" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["VWAP"],
                mode="lines",
                name="Session VWAP",
                line=dict(color="#d97706", width=1.8),
            ),
            secondary_y=False,
        )
    if show_vwap_bands:
        for mult, dash in [(1.0, "dot"), (2.0, "dash")]:
            for side, label in [("UPPER", f"+{mult:g}σ"), ("LOWER", f"-{mult:g}σ")]:
                col = f"VWAP_{side}_{mult:g}"
                if col in df.columns:
                    fig.add_trace(
                        go.Scatter(
                            x=df.index,
                            y=df[col],
                            mode="lines",
                            name=f"VWAP {label}",
                            line=dict(color="rgba(217, 119, 6, 0.55)", width=1.0, dash=dash),
                        ),
                        secondary_y=False,
                    )


def candlestick_chart(
    chart_df: pd.DataFrame,
    stock: str,
    bullish_ob=None,
    bearish_ob=None,
    current_price=None,
    forecast_price=None,
    sl_price=None,
    target_price=None,
    resistance_price=None,
    support_price=None,
    timeframe_label: str = "1D",
    show_vwap: bool = True,
    show_vwap_bands: bool = False,
):
    df = chart_df.copy().tail(65)
    for col in ("Open", "High", "Low", "Close"):
        if col in df.columns:
            df[col] = df[col].astype(float)

    if current_price is not None and not df.empty:
        px_val = float(current_price)
        if px_val > 0:
            last_idx = df.index[-1]
            df.loc[last_idx, "Close"] = px_val
            df.loc[last_idx, "High"] = max(float(df.loc[last_idx, "High"]), px_val)
            df.loc[last_idx, "Low"] = min(float(df.loc[last_idx, "Low"]), px_val)
            df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
            df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()

    if (show_vwap or show_vwap_bands) and "VWAP" not in df.columns and timeframe_label in {"15m", "1h", "4h"}:
        df_sess = filter_nse_regular_session(df)
        if not df_sess.empty:
            df = add_session_vwap(df_sess, bands=(1.0, 2.0))

    last_close = float(df["Close"].iloc[-1])
    prev_close = float(df["Close"].iloc[-2]) if len(df) > 1 else last_close
    is_up = last_close >= prev_close
    price_badge_color = "#089981" if is_up else "#f23645"

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    has_vol = "Volume" in df.columns and float(df["Volume"].astype(float).max()) > 0
    if has_vol:
        vol_s = df["Volume"].astype(float)
        vol_colors = [
            "rgba(8, 153, 129, 0.34)" if float(c) >= float(o) else "rgba(242, 54, 69, 0.34)"
            for c, o in zip(df["Close"], df["Open"])
        ]
        fig.add_trace(
            go.Bar(x=df.index, y=vol_s, name="Vol", marker_color=vol_colors, showlegend=False),
            secondary_y=True,
        )

    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name=stock,
            increasing=dict(line=dict(color="#089981", width=1.2), fillcolor="#089981"),
            decreasing=dict(line=dict(color="#f23645", width=1.2), fillcolor="#f23645"),
        ),
        secondary_y=False,
    )

    if "EMA20" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["EMA20"],
                mode="lines",
                name="EMA 20",
                line=dict(color="#2962ff", width=1.4),
            ),
            secondary_y=False,
        )

    if "EMA50" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["EMA50"],
                mode="lines",
                name="EMA 50",
                line=dict(color="#ff9800", width=1.4),
            ),
            secondary_y=False,
        )

    if timeframe_label in {"15m", "1h", "4h"}:
        _add_vwap_traces(fig, df, show_vwap=show_vwap, show_vwap_bands=show_vwap_bands)

    y_min_vis = float(df["Low"].min())
    y_max_vis = float(df["High"].max())

    bull_zone = _extract_ob_zone(bullish_ob)
    if bull_zone and bull_zone[1] >= y_min_vis * 0.92:
        fig.add_hrect(
            y0=bull_zone[0],
            y1=bull_zone[1],
            fillcolor="rgba(8, 153, 129, 0.12)",
            line=dict(color="rgba(8, 153, 129, 0.5)", width=1, dash="dot"),
            annotation_text="Bullish OB",
            annotation_position="top left",
            annotation_font=dict(size=10, color="#089981"),
        )

    bear_zone = _extract_ob_zone(bearish_ob)
    if bear_zone and bear_zone[0] <= y_max_vis * 1.08:
        fig.add_hrect(
            y0=bear_zone[0],
            y1=bear_zone[1],
            fillcolor="rgba(242, 54, 69, 0.12)",
            line=dict(color="rgba(242, 54, 69, 0.5)", width=1, dash="dot"),
            annotation_text="Bearish OB",
            annotation_position="bottom left",
            annotation_font=dict(size=10, color="#f23645"),
        )

    fig.add_hline(y=last_close, line=dict(color=price_badge_color, width=1, dash="dot"), secondary_y=False)

    countdown_txt = _candle_countdown_str(timeframe_label)
    badge_text = f"<b>{last_close:,.2f}</b><br><span style='font-size:9px'>{countdown_txt}</span>"
    fig.add_annotation(
        xref="paper",
        yref="y",
        x=1.005,
        y=last_close,
        text=badge_text,
        showarrow=False,
        xanchor="left",
        font=dict(color="white", size=11),
        bgcolor=price_badge_color,
        borderpad=4,
    )

    if has_vol:
        vol_s = df["Volume"].astype(float)
        last_vol = float(vol_s.iloc[-1])
        last_is_green = float(df["Close"].iloc[-1]) >= float(df["Open"].iloc[-1])
        vol_pill_bg = "#089981" if last_is_green else "#f23645"
        fig.add_annotation(
            xref="paper",
            yref="paper",
            x=1.005,
            y=0.06,
            text=f"<b>{_format_vol_short(last_vol)}</b>",
            showarrow=False,
            xanchor="left",
            font=dict(color="white", size=10),
            bgcolor=vol_pill_bg,
            borderpad=3,
        )

    if forecast_price is not None and pd.notna(forecast_price) and float(forecast_price) > 0:
        fc_val = float(forecast_price)
        fig.add_hline(
            y=fc_val,
            line=dict(color="#7c3aed", width=1.1, dash="dash"),
            annotation_text=f"AI Forecast: {fc_val:,.2f}",
            annotation_position="top left",
            annotation_font=dict(size=10, color="#7c3aed"),
            secondary_y=False,
        )

    if sl_price is not None and float(sl_price) > 0:
        sl_val = float(sl_price)
        fig.add_hline(
            y=sl_val,
            line=dict(color="#f23645", width=1.0, dash="dash"),
            annotation_text=f"SL: {sl_val:,.2f}",
            annotation_position="bottom right",
            annotation_font=dict(size=10, color="#f23645"),
            secondary_y=False,
        )

    if target_price is not None and float(target_price) > 0:
        tgt_val = float(target_price)
        fig.add_hline(
            y=tgt_val,
            line=dict(color="#089981", width=1.0, dash="dash"),
            annotation_text=f"Target: {tgt_val:,.2f}",
            annotation_position="top right",
            annotation_font=dict(size=10, color="#089981"),
            secondary_y=False,
        )

    if resistance_price is not None and float(resistance_price) > 0:
        res_val = float(resistance_price)
        fig.add_hline(
            y=res_val,
            line=dict(color="#ef4444", width=1.0, dash="dashdot"),
            annotation_text=f"Call OI Wall: {res_val:,.2f}",
            annotation_position="top right",
            annotation_font=dict(size=9, color="#ef4444"),
            secondary_y=False,
        )

    if support_price is not None and float(support_price) > 0:
        sup_val = float(support_price)
        fig.add_hline(
            y=sup_val,
            line=dict(color="#10b981", width=1.0, dash="dashdot"),
            annotation_text=f"Put OI Wall: {sup_val:,.2f}",
            annotation_position="bottom right",
            annotation_font=dict(size=9, color="#10b981"),
            secondary_y=False,
        )

    max_vol = float(df["Volume"].astype(float).max()) if has_vol else 1.0
    fig.update_layout(
        title=dict(
            text=f"<b>{stock}</b> · {timeframe_label} · NSE (INR)",
            font=dict(size=15, color="#0f172a"),
            x=0.01,
        ),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        height=540,
        margin=dict(l=12, r=85, t=48, b=28),
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="right",
            x=0.98,
            font=dict(size=11),
        ),
    )

    fig.update_yaxes(
        side="right",
        showgrid=True,
        gridcolor="#f1f5f9",
        zeroline=False,
        tickformat=",.2f",
        tickfont=dict(color="#0f172a", size=11),
        secondary_y=False,
    )
    fig.update_yaxes(range=[0, max_vol * 4.5], showgrid=False, showticklabels=False, secondary_y=True)
    fig.update_xaxes(
        showgrid=True,
        gridcolor="#f1f5f9",
        tickfont=dict(color="#64748b", size=11),
        rangebreaks=[dict(bounds=["sat", "mon"])],
    )
    return fig


@st.fragment(run_every=30)
def render_live_analysis_chart(
    selected_stock: str,
    timeframe: str,
    fallback_df: pd.DataFrame,
    internet_available: bool,
    bull_ob=None,
    bear_ob=None,
    fallback_price: Optional[float] = None,
    forecast_price: Optional[float] = None,
    sl_price: Optional[float] = None,
    target_price: Optional[float] = None,
    resistance_price: Optional[float] = None,
    support_price: Optional[float] = None,
    auto_refresh: bool = True,
    show_vwap: bool = True,
    show_vwap_bands: bool = False,
):
    if is_nse_market_open() or timeframe == "1D":
        tf_df = fetch_chart_timeframe_df(selected_stock, timeframe, online_status=internet_available)
    else:
        tf_df = pd.DataFrame()

    chart_source = tf_df if not tf_df.empty else fallback_df

    if chart_source is None or chart_source.empty:
        st.info("No chart history available for this symbol yet.")
        return

    live_quote = get_nifty50_live_quotes(selected_stock) if (is_nse_market_open() and internet_available) else None
    live_px = (
        float(live_quote["price"])
        if (live_quote and float(live_quote.get("price", 0.0)) > 0)
        else float(fallback_price or chart_source["Close"].iloc[-1])
    )

    fig = candlestick_chart(
        chart_df=chart_source,
        stock=selected_stock,
        bullish_ob=bull_ob,
        bearish_ob=bear_ob,
        current_price=live_px,
        forecast_price=forecast_price,
        sl_price=sl_price,
        target_price=target_price,
        resistance_price=resistance_price,
        support_price=support_price,
        timeframe_label=timeframe,
        show_vwap=show_vwap,
        show_vwap_bands=show_vwap_bands,
    )
    st.plotly_chart(
        fig,
        use_container_width=True,
        config=PLOTLY_TV_CONFIG,
        key=f"tv_chart_{selected_stock}_{timeframe}",
    )

    if auto_refresh and is_nse_market_open():
        st.caption("Auto-refreshing live chart every 30s • Use top-right toolbar to draw trendlines/boxes or scroll to zoom.")
    elif auto_refresh:
        st.caption("NSE is currently closed; using cached chart data without extra 30s network polling.")


def render_vwap_backtest_panel(trades_df: pd.DataFrame, regimes_df: pd.DataFrame) -> None:
    if trades_df is None or trades_df.empty:
        st.info("No VWAP pullback trades triggered on this window.")
        return

    merged = trades_df.copy()
    if regimes_df is not None and not regimes_df.empty and "regime" in regimes_df.columns:
        merged = merged.merge(regimes_df[["regime"]], left_on="session", right_index=True, how="left")
        merged["regime"] = merged["regime"].fillna("unlabeled")
    else:
        merged["regime"] = "unlabeled"

    ctrl_col, dl_col = st.columns([1.2, 0.8], vertical_alignment="bottom")
    options = ["All"] + sorted(merged["regime"].dropna().unique().tolist())
    selected_regime = ctrl_col.selectbox("Filter by Session Regime", options=options, key="vwap_regime_filter")

    filtered = merged if selected_regime == "All" else merged[merged["regime"] == selected_regime].copy()
    filtered = filtered.sort_values("entry_time").reset_index(drop=True)

    export_df = filtered.copy()
    export_df["entry_time_ist"] = pd.to_datetime(export_df["entry_time"]).dt.strftime("%Y-%m-%d %H:%M:%S IST")
    export_df["exit_time_ist"] = pd.to_datetime(export_df["exit_time"]).dt.strftime("%Y-%m-%d %H:%M:%S IST")
    export_df["net_ret_pct"] = (export_df["net_ret"] * 100.0).round(4)
    csv_bytes = export_df[
        ["session", "regime", "entry_time_ist", "exit_time_ist", "exit_reason", "bars_held", "entry_px", "exit_px", "net_ret_pct"]
    ].to_csv(index=False).encode("utf-8")

    dl_col.download_button(
        label=f"Download {selected_regime} Trades CSV",
        data=csv_bytes,
        file_name=f"vwap_trades_{selected_regime.lower().replace(' ', '_')}.csv",
        mime="text/csv",
        use_container_width=True,
        key="dl_vwap_trades_csv",
    )

    if not filtered.empty:
        eq = (1.0 + filtered["net_ret"]).cumprod() - 1.0
        fig_eq = go.Figure(
            go.Scatter(
                x=pd.to_datetime(filtered["exit_time"]),
                y=eq * 100.0,
                mode="lines+markers",
                name="Cumulative Return (%)",
                line=dict(color="#089981", width=2),
            )
        )
        fig_eq.update_layout(
            title=f"VWAP Pullback Equity Curve — {selected_regime}",
            yaxis_title="Return (%)",
            xaxis_title="Exit Time (IST)",
            template="plotly_white",
            hovermode="x unified",
            height=260,
            margin=dict(l=12, r=12, t=40, b=12),
        )
        st.plotly_chart(fig_eq, use_container_width=True, config=PLOTLY_TV_CONFIG)

    col_regime, col_trades = st.columns([1.0, 1.4], gap="medium")
    with col_regime:
        st.markdown("#### Regime Summary")
        rows = []
        for regime, grp in filtered.groupby("regime"):
            rets = grp["net_ret"]
            gains = rets[rets > 0].sum()
            losses = rets[rets < 0].abs().sum()
            pf = float(gains / losses) if losses > 0 else None
            rows.append(
                {
                    "Regime": regime,
                    "Trades": int(len(grp)),
                    "Win Rate (%)": round(float((rets > 0).mean() * 100.0), 2),
                    "Avg Return (%)": round(float(rets.mean() * 100.0), 3),
                    "Total Return (%)": round(float(((1.0 + rets).prod() - 1.0) * 100.0), 2),
                    "Profit Factor": round(pf, 2) if pf is not None else None,
                }
            )
        st.dataframe(
            pd.DataFrame(rows).sort_values("Trades", ascending=False),
            use_container_width=True,
            hide_index=True,
            column_config={
                "Trades": st.column_config.NumberColumn("Trades", format="%d"),
                "Win Rate (%)": st.column_config.NumberColumn("Win Rate (%)", format="%.2f"),
                "Avg Return (%)": st.column_config.NumberColumn("Avg Ret (%)", format="%+.3f"),
                "Total Return (%)": st.column_config.NumberColumn("Total Ret (%)", format="%+.2f"),
                "Profit Factor": st.column_config.NumberColumn("PF", format="%.2f"),
            },
        )

    with col_trades:
        st.markdown("#### Intrabar Trade Log")
        view = filtered.copy()
        view["net_ret_pct"] = view["net_ret"] * 100.0
        view["entry_time"] = pd.to_datetime(view["entry_time"]).dt.strftime("%Y-%m-%d %H:%M")
        view["exit_time"] = pd.to_datetime(view["exit_time"]).dt.strftime("%H:%M")
        st.dataframe(
            view[["entry_time", "exit_time", "exit_reason", "bars_held", "entry_px", "exit_px", "net_ret_pct"]],
            use_container_width=True,
            hide_index=True,
            height=340,
            column_config={
                "bars_held": st.column_config.NumberColumn("Bars", format="%d"),
                "entry_px": st.column_config.NumberColumn("Entry Px", format="%.2f"),
                "exit_px": st.column_config.NumberColumn("Exit Px", format="%.2f"),
                "net_ret_pct": st.column_config.NumberColumn("Net (%)", format="%+.3f"),
            },
        )


def render_breadth_and_movers(df: pd.DataFrame, top_n: int = 5):
    if df is None or df.empty or "Change %" not in df.columns:
        st.info("No scanner data available for breadth and top movers.")
        return

    bull_cnt = int((df["Change %"] > 0).sum())
    bear_cnt = int((df["Change %"] < 0).sum())
    flat_cnt = int((df["Change %"] == 0).sum())
    total = len(df)
    if total == 0:
        st.info("No scanner data available for breadth and top movers.")
        return

    st.subheader("📊 Bull–Bear Breadth Summary")
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("🟢 Bullish", f"{bull_cnt} / {total}", f"{(bull_cnt / total * 100):.1f}%")
    b2.metric("🔴 Bearish", f"{bear_cnt} / {total}", f"-{(bear_cnt / total * 100):.1f}%")
    b3.metric("⚪ Flat", f"{flat_cnt} / {total}")
    b4.metric("Avg % Move", f"{df['Change %'].mean():+.2f}%")

    breadth_df = pd.DataFrame(
        {"Sentiment": ["Bullish", "Bearish", "Flat"], "Count": [bull_cnt, bear_cnt, flat_cnt]}
    )
    fig_breadth = px.bar(
        breadth_df,
        x="Count",
        y="Sentiment",
        color="Sentiment",
        orientation="h",
        text="Count",
        color_discrete_map={"Bullish": "#10b981", "Bearish": "#ef4444", "Flat": "#94a3b8"},
        title="NIFTY 50 Breadth Split",
    )
    fig_breadth.update_layout(
        template="plotly_white",
        height=210,
        showlegend=False,
        margin=dict(l=10, r=10, t=35, b=10),
    )
    st.plotly_chart(fig_breadth, use_container_width=True)

    st.subheader("🚀 Top Gainers & 📉 Top Losers")
    cols_show = ["Stock", "Sector", "Price", "Change %", "Rel Vol", "Signal"]
    gainers = df.sort_values("Change %", ascending=False).head(top_n)[cols_show].copy()
    losers = df.sort_values("Change %", ascending=True).head(top_n)[cols_show].copy()

    for tbl in (gainers, losers):
        tbl["Price"] = tbl["Price"].map(lambda x: f"₹{x:,.2f}" if pd.notna(x) else "—")
        tbl["Change %"] = tbl["Change %"].map(lambda x: f"{x:+.2f}%" if pd.notna(x) else "—")
        tbl["Rel Vol"] = tbl["Rel Vol"].map(lambda x: f"{x:.2f}x" if pd.notna(x) else "—")

    g_col, l_col = st.columns(2)
    with g_col:
        st.markdown("#### 🟢 Top Gainers")
        st.dataframe(gainers, use_container_width=True, hide_index=True)
    with l_col:
        st.markdown("#### 🔴 Top Losers")
        st.dataframe(losers, use_container_width=True, hide_index=True)


def render_sector_treemap(df: pd.DataFrame):
    if df is None or df.empty or "Sector" not in df.columns or "Turnover (Cr)" not in df.columns:
        st.info("No scanner data available for the sector heatmap.")
        return

    st.subheader("🗺️ Sector Heatmap & Money Flow")
    map_df = df.copy()
    map_df["Tile Size"] = map_df["Turnover (Cr)"].astype(float).clip(lower=0.1)

    fig_tree = px.treemap(
        map_df,
        path=["Sector", "Stock"],
        values="Tile Size",
        color="Change %",
        color_continuous_scale=[[0.0, "#ef4444"], [0.5, "#e2e8f0"], [1.0, "#10b981"]],
        color_continuous_midpoint=0.0,
        hover_data={
            "Price": ":,.2f",
            "Change %": ":+.2f",
            "Rel Vol": ":.2f",
            "Turnover (Cr)": ":,.2f",
            "Score": True,
            "Tile Size": False,
        },
        title="Sector Rotation (Size = Turnover ₹ Cr, Color = Change %)",
    )
    fig_tree.update_traces(texttemplate="<b>%{label}</b><br>%{color:+.2f}%", textposition="middle center")
    fig_tree.update_layout(template="plotly_white", height=420, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig_tree, use_container_width=True)


def render_position_size_calculator(symbol: str, current_px: float, suggested_sl: Optional[float] = None):
    st.subheader("📐 Position Size Calculator")
    default_sl = (
        float(suggested_sl)
        if (suggested_sl is not None and 0 < suggested_sl < current_px)
        else round(current_px * 0.98, 2)
    )

    c1, c2, c3, c4 = st.columns(4)
    capital = float(
        c1.number_input("Account Capital (₹)", min_value=1000.0, value=100000.0, step=5000.0, key=f"cap_{symbol}")
    )
    risk_pct = float(
        c2.number_input("Max Risk per Trade (%)", min_value=0.1, max_value=20.0, value=1.0, step=0.25, key=f"risk_{symbol}")
    )
    entry_px = float(
        c3.number_input("Entry Price (₹)", min_value=0.05, value=float(current_px), step=0.5, key=f"entry_{symbol}")
    )
    sl_px = float(
        c4.number_input("Stop-Loss Price (₹)", min_value=0.05, value=default_sl, step=0.5, key=f"sl_{symbol}")
    )

    max_risk_inr = capital * (risk_pct / 100.0)
    risk_per_share = entry_px - sl_px

    if risk_per_share <= 0:
        st.warning("For a long trade, Stop-Loss Price must be lower than Entry Price.")
        return

    qty = int(max_risk_inr // risk_per_share)
    position_value = qty * entry_px
    actual_risk = qty * risk_per_share

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Recommended Shares", f"{qty}")
    m2.metric("Max Risk Budget", f"₹{max_risk_inr:,.2f}")
    m3.metric("Position Value", f"₹{position_value:,.2f}")
    m4.metric("Actual Risk @ SL", f"₹{actual_risk:,.2f}", f"{(actual_risk / capital * 100):.2f}% of cap")

    if qty > 0:
        if st.button(f"➕ Buy {qty} {symbol} @ ₹{entry_px:,.2f} into Persistent Portfolio", key=f"send_pf_{symbol}"):
            buy_holding(symbol, qty, entry_px)
            st.success(f"Saved {qty} shares of {symbol} @ ₹{entry_px:,.2f} to portfolio_data.json!")


def open_stock_chart(symbol: str) -> None:
    """Navigates directly to the analysis chart page for the given symbol."""
    clean = str(symbol).strip()
    if clean:
        st.session_state._pending_analysis_stock = clean
        st.rerun()


def render_clickable_stock_table(
    df: pd.DataFrame,
    key: str,
    column_config: Optional[dict] = None,
    stock_col: str = "Stock",
) -> None:
    """Renders a dataframe where clicking any stock row opens its chart in analysis."""
    if df is None or df.empty:
        return

    st.caption("Click any stock row below to open its interactive chart.")
    event = st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key=key,
        column_config=column_config,
    )
    selected_rows = event.selection.rows if (event and hasattr(event, "selection")) else []
    if selected_rows:
        row_idx = selected_rows[0]
        if 0 <= row_idx < len(df) and stock_col in df.columns:
            chosen_stock = str(df.iloc[row_idx][stock_col])
            open_stock_chart(chosen_stock)

def open_stock_footprint(symbol: str) -> None:
    """Navigates directly to the Footprint & Order Flow view for the given symbol."""
    clean = str(symbol).strip()
    if clean:
        st.session_state["selected_symbol"] = clean
        st.session_state["selected_analysis_stock"] = clean
        st.session_state["pending_nav_page"] = "Footprint"
        st.rerun()