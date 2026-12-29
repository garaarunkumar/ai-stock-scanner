import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.broker_ws_adapter import MultiplexedBrokerWSAdapter
from core.config import STOCKS
from core.feed_buffer import TradeTapeManager, aggregate_to_footprint
from core.persistence import buy_holding
from core.technicals import compute_footprint_metrics
from ui.charts import PLOTLY_TV_CONFIG


@st.cache_resource
def get_ws_stack():
    holder: dict[str, MultiplexedBrokerWSAdapter] = {}

    def on_unsubscribe(sym: str) -> None:
        adapter = holder.get("adapter")
        if adapter is not None:
            adapter.unsubscribe_symbol(sym)

    manager = TradeTapeManager(
        max_trades=10000,
        retention_seconds=3600,
        stale_after_seconds=5.0,
        on_unsubscribe=on_unsubscribe,
    )
    adapter = MultiplexedBrokerWSAdapter(
        url=os.getenv("BROKER_WS_URL", "wss://example.broker/feed"),
        manager=manager,
        auth_token=os.getenv("BROKER_WS_TOKEN"),
        debounce_seconds=0.15,
    )
    holder["adapter"] = adapter
    return manager, adapter


def _build_demo_footprint_bars(
    symbol: str,
    tick_size: float = 1.0,
    ratio: float = 3.0,
    absorption_mult: float = 2.5,
    bars: int = 8,
) -> list[dict]:
    """Deterministic multi-bar cluster preview until live WS ticks arrive."""
    rng = np.random.default_rng(abs(hash(symbol)) % (2**32))
    base = float(rng.uniform(1220.0, 1340.0))
    levels = 10
    bar_list = []

    for b in range(bars):
        drift = float(rng.normal(0.4, 2.2))
        base = max(50.0, base + drift)
        center = round(base / tick_size) * tick_size
        prices = [center + (i - levels // 2) * tick_size for i in range(levels)]
        rows = []
        for p in prices:
            bid_vol = float(rng.integers(40, 460))
            ask_vol = float(rng.integers(40, 480))
            if rng.random() < 0.14:
                ask_vol *= ratio + 0.6
            elif rng.random() < 0.14:
                bid_vol *= ratio + 0.6
            rows.append({"price": p, "bid_vol": bid_vol, "ask_vol": ask_vol})

        ladder = pd.DataFrame(rows).sort_values("price", ascending=False)
        metrics = compute_footprint_metrics(
            ladder, ratio=ratio, absorption_mult=absorption_mult
        )
        poc_price = float(metrics.loc[metrics["total_vol"].idxmax(), "price"])
        bar_list.append({
            "label": f"{9 + (b * 15) // 60:02d}:{(b * 15) % 60:02d}",
            "df": metrics,
            "poc_price": poc_price,
        })
    return bar_list


def _render_footprint_matrix(bars: list[dict], symbol: str) -> go.Figure:
    """Multi-bar Bid x Ask cluster heatmap with gold POC borders & right INR axis."""
    all_prices = sorted(
        {float(p) for bar in bars for p in bar["df"]["price"].tolist()},
        reverse=True,
    )
    price_to_row = {p: idx for idx, p in enumerate(all_prices)}
    x_labels = [bar["label"] for bar in bars]

    z_delta = np.full((len(all_prices), len(bars)), np.nan)
    hover_text = [["" for _ in bars] for _ in all_prices]
    cell_text = [["" for _ in bars] for _ in all_prices]

    poc_x, poc_y = [], []
    imb_x, imb_y = [], []

    for col_idx, bar in enumerate(bars):
        df = bar["df"]
        for row in df.itertuples():
            r_idx = price_to_row[float(row.price)]
            bid_v = int(row.bid_vol)
            ask_v = int(row.ask_vol)
            delta = int(row.delta)
            z_delta[r_idx, col_idx] = delta
            cell_text[r_idx][col_idx] = f"{bid_v} × {ask_v}"
            hover_text[r_idx][col_idx] = (
                f"Bar: {bar['label']}<br>"
                f"Price: ₹{row.price:,.2f}<br>"
                f"Bid: {bid_v:,} | Ask: {ask_v:,}<br>"
                f"Delta: {delta:+,}<br>"
                f"Signal: {row.signal or '—'}"
            )
            if abs(float(row.price) - bar["poc_price"]) < 1e-6:
                poc_x.append(col_idx)
                poc_y.append(r_idx)
            if row.signal in ("Stacked Buy", "Stacked Sell"):
                imb_x.append(col_idx)
                imb_y.append(r_idx)

    fig = go.Figure(
        data=go.Heatmap(
            z=z_delta,
            x=x_labels,
            y=[f"₹{p:,.2f}" for p in all_prices],
            text=cell_text,
            texttemplate="%{text}",
            textfont={"size": 10, "color": "#f8fafc"},
            hovertext=hover_text,
            hoverinfo="text",
            colorscale=[
                [0.0, "#7f1d1d"],
                [0.45, "#3f1d24"],
                [0.5, "#16202a"],
                [0.55, "#13382c"],
                [1.0, "#089981"],
            ],
            zmid=0,
            xgap=4,
            ygap=3,
            showscale=False,
        )
    )

    if imb_x:
        fig.add_trace(
            go.Scatter(
                x=[x_labels[i] for i in imb_x],
                y=[f"₹{all_prices[i]:,.2f}" for i in imb_y],
                mode="markers",
                marker=dict(
                    symbol="square-open",
                    size=26,
                    color="#38bdf8",
                    line=dict(width=1.5, color="#38bdf8"),
                ),
                name="Stacked Imbalance",
                hoverinfo="skip",
            )
        )

    if poc_x:
        fig.add_trace(
            go.Scatter(
                x=[x_labels[i] for i in poc_x],
                y=[f"₹{all_prices[i]:,.2f}" for i in poc_y],
                mode="markers",
                marker=dict(
                    symbol="square-open",
                    size=30,
                    color="#f59e0b",
                    line=dict(width=2.5, color="#f59e0b"),
                ),
                name="POC",
                hoverinfo="skip",
            )
        )

    fig.update_layout(
        paper_bgcolor="#0f172a",
        plot_bgcolor="#0f172a",
        font=dict(color="#cbd5e1", size=11),
        height=520,
        margin=dict(l=12, r=76, t=24, b=36),
        xaxis=dict(
            title=f"{symbol} — Footprint Bars (Bid × Ask)",
            showgrid=False,
            side="bottom",
        ),
        yaxis=dict(
            side="right",
            showgrid=True,
            gridcolor="rgba(148, 163, 184, 0.12)",
            autorange="reversed",
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    return fig


def render_footprint_page():
    st.markdown(
        """
        <style>
        .fp-terminal {
            background: #0f172a;
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 14px;
            padding: 16px 18px;
            color: #e2e8f0;
        }
        .fp-kpi {
            background: #111c2d;
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-left: 3px solid #f59e0b;
            border-radius: 10px;
            padding: 12px 14px;
            margin-bottom: 10px;
            text-align: right;
        }
        .fp-kpi-label {
            font-size: 0.78rem;
            color: #94a3b8;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        .fp-kpi-val {
            font-size: 1.35rem;
            font-weight: 700;
            color: #f8fafc;
            margin-top: 2px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("🧩 Footprint & Order Flow")
    st.caption(
        "Institutional dark-slate Bid × Ask cluster matrix, POC borders, delta, absorption & stacked imbalances"
    )

    manager, adapter = get_ws_stack()

    default_sym = st.session_state.get(
        "selected_symbol", st.session_state.get("selected_analysis_stock", STOCKS[0])
    )
    default_idx = STOCKS.index(default_sym) if default_sym in STOCKS else 0

    c_sym, c_tick, c_ratio, c_abs, c_win, c_mode = st.columns([2.1, 1, 1, 1, 1, 1.2])
    symbol = c_sym.selectbox("Stock", STOCKS, index=default_idx, key="fp_stock_select")
    st.session_state["selected_symbol"] = symbol
    st.session_state["selected_analysis_stock"] = symbol

    tick_size = c_tick.number_input("Tick / Bucket", min_value=0.05, value=1.0, step=0.25)
    ratio = c_ratio.slider("Imbalance Ratio", min_value=2.0, max_value=5.0, value=3.0, step=0.5)
    abs_mult = c_abs.slider("Absorb Mult", min_value=1.5, max_value=5.0, value=2.5, step=0.5)
    lookback = c_win.selectbox("Window (s)", [60, 180, 300, 600, 900], index=2)
    preview_demo = c_mode.checkbox("Demo Tape if Idle", value=True)

    ctrl1, ctrl2, ctrl3 = st.columns([2.5, 1, 1])
    auto_cleanup = ctrl1.checkbox("Unsubscribe other symbols automatically", value=True)
    if ctrl2.button("Unsubscribe Active", use_container_width=True):
        adapter.unsubscribe_symbol(symbol)
        st.rerun()
    if ctrl3.button("Buy 1 (Market Ref)", use_container_width=True):
        fp_cur = st.session_state.get("fp_df")
        if isinstance(fp_cur, pd.DataFrame) and not fp_cur.empty:
            buy_holding(symbol, 1, float(fp_cur["price"].iloc[0]))
            st.toast(f"Bought 1 {symbol}")

    if auto_cleanup:
        manager.unsubscribe_others(symbol)

    buffer = adapter.subscribe_symbol(symbol)
    ws_meta = adapter.status()

    @st.fragment(run_every="1s")
    def live_footprint_panel():
        meta = buffer.status()
        age_txt = "no ticks" if meta["age_seconds"] is None else f"{meta['age_seconds']:.1f}s"
        state_txt = "STALE / RECONNECTING" if meta["is_stale"] else "LIVE"

        state_key = f"{symbol}|{tick_size}|{ratio}|{abs_mult}|{lookback}"
        if (
            meta["version"] != st.session_state.get("fp_version", -1)
            or state_key != st.session_state.get("fp_state_key", "")
        ):
            trades_df = buffer.snapshot(lookback_seconds=lookback)
            ladder = aggregate_to_footprint(trades_df, tick_size=tick_size)
            fp = compute_footprint_metrics(ladder, ratio=ratio, absorption_mult=abs_mult)
            st.session_state["fp_df"] = fp
            st.session_state["fp_version"] = meta["version"]
            st.session_state["fp_state_key"] = state_key

        fp = st.session_state.get("fp_df", pd.DataFrame())
        using_demo = False

        if fp.empty and preview_demo:
            bars = _build_demo_footprint_bars(symbol, tick_size, ratio, abs_mult, bars=8)
            fp = bars[-1]["df"]
            using_demo = True
        elif fp.empty:
            st.info(
                f"Waiting for live WebSocket trade prints for {symbol}. "
                "Enable *Demo Tape if Idle* or set BROKER_WS_URL."
            )
            return
        else:
            bars = [{"label": "LIVE", "df": fp, "poc_price": float(fp.loc[fp["total_vol"].idxmax(), "price"])}]

        poc_row = fp.loc[fp["total_vol"].idxmax()]
        bar_delta = int(fp["delta"].sum())
        poc_price = float(poc_row["price"])
        stacked_cnt = int(fp["signal"].isin(["Stacked Buy", "Stacked Sell"]).sum())
        abs_cnt = int((fp["absorption"] != "").sum())

        st.caption(
            f"Feed: {'DEMO TAPE' if using_demo else state_txt} | "
            f"WS Connected: {ws_meta['connected']} | Age: {age_txt} | Buffered: {meta['buffered_trades']}"
        )

        chart_col, rail_col = st.columns([4.4, 1.2])
        with chart_col:
            fig = _render_footprint_matrix(bars, symbol)
            st.plotly_chart(
                fig,
                use_container_width=True,
                config=PLOTLY_TV_CONFIG,
                key=f"fp_matrix_{symbol}_{using_demo}",
            )

        with rail_col:
            delta_color = "#10b981" if bar_delta >= 0 else "#ef4444"
            for label, val, accent in [
                ("Bar Delta", f"{bar_delta:+,}", delta_color),
                ("POC Price", f"₹{poc_price:,.2f}", "#f59e0b"),
                ("POC Volume", f"{int(poc_row['total_vol']):,}", "#38bdf8"),
                ("Stacked Signals", f"{stacked_cnt}", "#a78bfa"),
                ("Absorption Rows", f"{abs_cnt}", "#f97316"),
            ]:
                st.markdown(
                    f"""
                    <div class="fp-kpi" style="border-left-color:{accent};">
                        <div class="fp-kpi-label">{label}</div>
                        <div class="fp-kpi-val">{val}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        summary_rows = []
        for b in bars:
            bdf = b["df"]
            summary_rows.append({
                "Bar": b["label"],
                "Aggressor Bid": int(bdf["bid_vol"].sum()),
                "Aggressor Ask": int(bdf["ask_vol"].sum()),
                "Delta": int(bdf["delta"].sum()),
                "POC (₹)": round(float(b["poc_price"]), 2),
                "Stacked": int(bdf["signal"].isin(["Stacked Buy", "Stacked Sell"]).sum()),
                "Absorption": int((bdf["absorption"] != "").sum()),
            })
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    live_footprint_panel()