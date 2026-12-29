import numpy as np
import streamlit as st
import plotly.graph_objects as go
from textblob import TextBlob
from core.advanced_ai import fetch, indicators, predict, signal
from core.config import STOCKS


def render_advanced_ai_panel(selected_stock, key_prefix="analysis"):
    st.subheader("Advanced AI Direction & Research Signals")
    st.caption("Separate from the existing scanner score and price forecast. Daily-history model; not an intraday or executable signal.")
    period = st.selectbox("AI training history", ["5y", "10y", "2y"], key=f"{key_prefix}_ai_period")
    headlines = st.text_area("Optional genuine headlines, one per line", key=f"{key_prefix}_ai_headlines")
    if not st.button("Run Advanced AI", key=f"{key_prefix}_ai_run"):
        st.info("Click Run Advanced AI to evaluate the selected stock without slowing the market scanner.")
        return
    try:
        with st.spinner("Evaluating daily historical data..."):
            d = indicators(fetch(selected_stock, period))
            probability, metrics = predict(d)
            texts = [t.strip() for t in headlines.splitlines() if t.strip()]
            sentiment = float(np.mean([TextBlob(t).sentiment.polarity for t in texts])) if texts else 0.0
            decision = signal(d, probability, sentiment)
        last = d.iloc[-1]
        a,b,c,e = st.columns(4)
        a.metric("Latest daily close", f"{last['Close']:,.2f}")
        b.metric("Model P(next day UP)", f"{probability:.1%}")
        c.metric("Test accuracy", f"{metrics['Accuracy']:.1%}")
        e.metric("Balanced accuracy", f"{metrics['Balanced accuracy']:.1%}")
        st.info(f"AI research signal: **{decision}** | Test samples: {metrics['Test observations']} | Headline sentiment: {sentiment:+.2f}")
        st.caption(f"Last daily candle: {d.index[-1].date()}. Uncalibrated model probability; no guarantee. Empty headlines mean neutral sentiment, not verified neutral news.")
        fig=go.Figure()
        fig.add_trace(go.Candlestick(x=d.index,open=d['Open'],high=d['High'],low=d['Low'],close=d['Close'],name="Daily OHLC"))
        for col in ["EMA20","EMA50","SMA200","BB_upper","BB_lower"]:
            fig.add_trace(go.Scatter(x=d.index,y=d[col],mode="lines",name=col))
        fig.update_layout(height=480,xaxis_rangeslider_visible=False)
        st.plotly_chart(fig, use_container_width=True)
        st.line_chart(d[["RSI"]].tail(250))
        st.line_chart(d[["MACD","MACD_signal"]].tail(250))
        atr=float(last['ATR'])
        st.caption(f"ATR(14): {atr:.2f}. Illustrative long-side stop: {last['Close']-2*atr:.2f}; target: {last['Close']+3*atr:.2f}. These are not suitable short-side levels.")
        st.download_button("Download AI indicators CSV",d.to_csv().encode(),file_name=f"{selected_stock}_ai_indicators.csv",mime="text/csv",key=f"{key_prefix}_ai_csv")
    except Exception as exc:
        st.error(f"Advanced AI unavailable: {exc}")


def render_advanced_ai_page():
    st.title("Advanced AI Stock Research")
    default=st.session_state.get("selected_analysis_stock",STOCKS[0])
    symbol=st.selectbox("Select stock",STOCKS,index=STOCKS.index(default) if default in STOCKS else 0,key="advanced_ai_stock")
    st.session_state.selected_analysis_stock=symbol
    render_advanced_ai_panel(symbol,key_prefix="advanced_page")
