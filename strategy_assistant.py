import json
import os
from typing import Optional

import pandas as pd
import streamlit as st

from core.data_fetcher import check_internet_connection
from core.technicals import calculate_atr, calculate_macd, calculate_rsi


def build_strategy_plan(
    df: pd.DataFrame,
    style: str,
    capital: float,
    risk_pct: float = 0.75,
) -> dict:
    if df is None or df.empty or len(df) < 25:
        return {"ready": False, "message": "Not enough price history to build a strategy."}

    work = df.copy()
    close = work["Close"].astype(float)

    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    ema200 = close.ewm(span=200, adjust=False).mean()
    rsi = calculate_rsi(work, 14)
    macd_line, macd_signal = calculate_macd(work)
    atr = calculate_atr(work, 14)

    price = float(close.iloc[-1])
    atr_value = float(atr.iloc[-1]) if pd.notna(atr.iloc[-1]) else price * 0.02
    rsi_value = float(rsi.iloc[-1])
    e20, e50, e200 = float(ema20.iloc[-1]), float(ema50.iloc[-1]), float(ema200.iloc[-1])
    macd_bull = float(macd_line.iloc[-1]) > float(macd_signal.iloc[-1])

    if "Volume" in work.columns and not work["Volume"].empty:
        vol_s = work["Volume"].astype(float)
        volume = float(vol_s.iloc[-1])
        avg_volume = float(vol_s.tail(20).mean())
    else:
        volume = 0.0
        avg_volume = 0.0
    rel_volume = volume / avg_volume if avg_volume > 0 else 1.0

    bullish_points = int(e20 > e50) + int(price > e200) + int(macd_bull) + int(50 <= rsi_value <= 70)
    bearish_points = int(e20 < e50) + int(price < e200) + int(not macd_bull) + int(rsi_value < 45)
    if bullish_points >= 3:
        bias = "Bullish"
    elif bearish_points >= 3:
        bias = "Bearish"
    else:
        bias = "Mixed / sideways"

    style_params = {
        "Intraday": (0.8, 1.2, "15m/1h candles are recommended for intraday planning."),
        "Swing Trading": (1.5, 3.0, "Daily candles are suitable for a multi-day swing scenario."),
        "Long-term": (2.5, 5.0, "Use weekly/monthly context before making long-term decisions."),
    }
    stop_mult, target_mult, style_note = style_params.get(
        style, (1.5, 3.0, "Daily candles are suitable for a multi-day swing scenario.")
    )
    stop = max(price - stop_mult * atr_value, 0.01)
    target = price + target_mult * atr_value
    risk_budget = max(float(capital), 0.0) * (float(risk_pct) / 100.0)
    risk_per_share = max(price - stop, 0.01)
    qty_by_risk = int(risk_budget // risk_per_share)
    qty_by_cash = int(max(float(capital), 0.0) // price) if price > 0 else 0
    quantity = max(0, min(qty_by_risk, qty_by_cash))

    reasons = [
        f"EMA20 {'above' if e20 > e50 else 'below'} EMA50",
        f"RSI(14) is {rsi_value:.1f}",
        f"MACD is {'above' if macd_bull else 'below'} its signal line",
        f"Relative volume is {rel_volume:.2f}x its 20-bar average",
    ]
    warnings = [style_note]
    if bias != "Bullish":
        warnings.append("Trend filters are not strongly bullish; treat the long setup as unconfirmed.")
    if quantity == 0:
        warnings.append("Position size is zero at this capital and risk setting.")
    if style == "Intraday" and len(work) > 0:
        warnings.append("Intraday mode uses the selected chart timeframe; daily data is not an intraday signal.")

    return {
        "ready": True,
        "bias": bias,
        "price": price,
        "atr": atr_value,
        "rsi": rsi_value,
        "ema20": e20,
        "ema50": e50,
        "ema200": e200,
        "macd_bull": macd_bull,
        "rel_volume": rel_volume,
        "entry_low": round(price - 0.25 * atr_value, 2),
        "entry_high": round(price + 0.25 * atr_value, 2),
        "stop": round(stop, 2),
        "target": round(target, 2),
        "risk_budget": round(risk_budget, 2),
        "risk_per_share": round(risk_per_share, 2),
        "quantity": quantity,
        "reasons": reasons,
        "warnings": warnings,
        "risk_pct": float(risk_pct),
        "style": style,
    }


def _get_openai_api_key() -> str:
    try:
        secret_key = str(st.secrets.get("OPENAI_API_KEY", "")).strip()
    except Exception:
        secret_key = ""
    return secret_key or os.getenv("OPENAI_API_KEY", "").strip()


def ask_strategy_assistant(
    question: str,
    context: dict,
    conversation_history: Optional[list[dict]] = None,
) -> tuple[str, str]:
    api_key = _get_openai_api_key()
    if api_key and check_internet_connection():
        try:
            from openai import OpenAI

            client = OpenAI(api_key=api_key, timeout=25.0, max_retries=1)
            system_prompt = (
                "You are an educational Indian equity-market analysis assistant for an NSE NIFTY 50 dashboard. "
                "Answer conversationally and use the recent conversation history to understand follow-up questions. "
                "Use only supplied app context for current prices, indicators, market breadth, data quality, "
                "Random Forest estimates and strategy levels. Never invent prices or missing readings. "
                "If data is stale or cached, clearly say so and do not present it as live. "
                "Keep answers clear and practical."
            )
            messages = [{"role": "system", "content": system_prompt}]
            for item in (conversation_history or [])[-10:]:
                role = item.get("role")
                content = str(item.get("content", "")).strip()
                if role in ("user", "assistant") and content:
                    messages.append({"role": role, "content": content[:3000]})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Current dashboard context (authoritative for this turn): "
                        f"{json.dumps(context, default=str)}\nQuestion: {question}"
                    ),
                }
            )
            response = client.chat.completions.create(
                model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
                messages=messages,
                temperature=0.3,
                max_tokens=650,
            )
            answer = response.choices[0].message.content
            return (
                answer or "No response returned. Please ask that again.",
                "OpenAI assistant • conversation history enabled",
            )
        except Exception as exc:
            fallback_error = f"OpenAI unavailable ({type(exc).__name__}); switched to local assistant."
    elif api_key:
        fallback_error = "Internet connection unavailable; using local rule-based assistant."
    else:
        fallback_error = "OpenAI API key not configured; using local rule-based assistant."

    q = (question or "").strip().lower()
    bias = context.get("bias", "Unknown")
    reasons = context.get("reasons", [])
    stock = context.get("stock", "the selected stock")
    style = context.get("style", "selected")
    quantity = context.get("quantity", "N/A")
    entry = context.get("entry_zone", [None, None])
    stop = context.get("stop_reference")
    target = context.get("target_reference")
    rf_price = context.get("random_forest_next_day_estimate")
    rf_return = context.get("random_forest_return_pct")
    rf_mae = context.get("random_forest_cross_validation_mae_pct")
    snap = context.get("nifty50_market_snapshot") or {}
    data_qual = context.get("data_quality", "Unknown")

    if any(word in q for word in ("hi", "hello", "hey", "good morning", "good evening")):
        reply = (
            "Hi! I'm your stock strategy assistant. I can explain the current market snapshot, "
            "trend/bias, EMA/RSI/MACD/ATR indicators, risk sizing, stop/target levels, "
            "trading styles, or the Random Forest estimate."
        )
    elif any(word in q for word in ("market", "nifty", "breadth", "gainer", "loser", "today")):
        if "advancers" in snap:
            gainers_txt = ", ".join(
                f"{g['Stock'].replace('.NS', '')} ({g['Change %']:+.2f}%)"
                for g in snap.get("top_gainers", [])
            )
            losers_txt = ", ".join(
                f"{loser['Stock'].replace('.NS', '')} ({loser['Change %']:+.2f}%)"
                for loser in snap.get("top_losers", [])
            )
            reply = (
                f"In the loaded NIFTY 50 scan ({snap.get('stocks_with_data', 0)} stocks), "
                f"there are **{snap['advancers']} advancers**, **{snap['decliners']} decliners**, and "
                f"**{snap['unchanged']} unchanged** (average move: **{snap['average_change_pct']:+.2f}%**). "
                + (f"Top gainers: {gainers_txt}. " if gainers_txt else "")
                + (f"Top losers: {losers_txt}. " if losers_txt else "")
            )
        else:
            reply = f"No NIFTY 50 market snapshot is available right now ({snap.get('feed_status', '')})."
    elif any(word in q for word in ("data", "live", "offline", "cache", "stale")):
        reply = (
            f"Current data quality for {stock}: **{data_qual}** "
            f"(Internet: **{context.get('internet_available', False)}**)."
        )
    elif any(word in q for word in ("bias", "trend", "bullish", "bearish", "mixed")):
        reply = f"For {stock} ({style}), bias is **{bias}**. " + ("; ".join(reasons) if reasons else "")
    elif any(word in q for word in ("rsi", "ema", "macd", "volume", "indicator")):
        reply = f"For {stock}, readings: " + ("; ".join(reasons) if reasons else "unavailable.")
    elif any(word in q for word in ("risk", "quantity", "shares", "position size", "capital")):
        reply = (
            f"At {context.get('risk_pct', 0.75)}% risk on "
            f"₹{float(context.get('capital', 0.0)):,.2f}, quantity is **{quantity} shares**."
        )
    elif any(word in q for word in ("stop", "target", "entry", "price level")):
        reply = f"{stock} ({style}): entry zone {entry}, stop ₹{stop}, target ₹{target}."
    elif any(word in q for word in ("random forest", "forecast", "prediction", "predict")):
        if rf_price is not None and pd.notna(rf_price):
            mae_str = (
                f" (CV MAE: ±{float(rf_mae):.2f}%)"
                if rf_mae is not None and pd.notna(rf_mae)
                else ""
            )
            reply = (
                f"Random Forest estimate for {stock}: ₹{float(rf_price):,.2f} "
                f"({float(rf_return):+.2f}%){mae_str}."
            )
        else:
            reply = "Random Forest estimate is unavailable for empty or insufficient data."
    else:
        reply = (
            "Ask about the **market/today**, **bias/trend**, **indicators (RSI/EMA/MACD)**, "
            "**risk/quantity**, **entry/stop/target**, or **Random Forest forecast**."
        )

    return reply, fallback_error